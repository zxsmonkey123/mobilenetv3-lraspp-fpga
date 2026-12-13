"""Bind pipelined stem build inputs to the tested artifacts and validate a release run."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import zlib
from zipfile import ZipFile

from program_binary import encode_program, export_program

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "fpga/build"
ARTIFACTS = ("system.bit", "system.hdf", "system.dcp", "ps7_init.tcl", "acceptance.txt", "signoff_pass.txt")
CORE = ("compute_conv.v", "twin_mul.v", "dw_pair_mul.v", "requant_lane.v", "requant_product.v", "write_pointwise.v", "load_rgb_windows.v")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_new(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, indent=2)
        out.write("\n")


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def hashes(files):
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files)}


def source_hashes():
    return hashes(list((ROOT / "fpga/hls").glob("*.*"))
                  + list((ROOT / "fpga/rtl").glob("*.v"))
                  + [ROOT / f"scripts/{name}.py" for name in (
                      "retime_point_mul", "add_dw_read_counter", "add_layer_counters", "install_pool_tap")])


def rtl_hashes(folder):
    require(folder.is_dir(), f"Missing RTL directory: {folder}")
    return hashes(list(folder.glob("*.v")) + list(folder.glob("*.dat")))


def fastconv(build_id):
    return BUILD / f"hls_fastconv_{build_id}_rtap/solution/impl/ip/hdl/verilog"


def ip_record(build_id):
    ip = fastconv(build_id)
    return (ip.parent.parent / "ip_provenance.json",
            {"sources": source_hashes(), "rtl": rtl_hashes(ip)})


def check_ip(build_id):
    path, expected = ip_record(build_id)
    require(read(path) == expected, "HLS provenance mismatch")


def signoff(folder):
    def fields(name):
        return dict(x.split("=", 1) for x in (folder / name).read_text().splitlines())
    signed, implemented = fields("signoff_pass.txt"), fields("acceptance.txt")
    require(abs(float(implemented["actual_mhz"]) - 125) < 0.001
            and all(float(row[key]) >= 0 for row in (signed, implemented)
                    for key in ("WNS_ns", "WHS_ns"))
            and int(signed["critical_drc"]) == 0 and 0 < int(signed["DSP"]) <= 220,
            "125 MHz signoff failed")


def build_receipt(build_id):
    folder = BUILD / build_id
    check_ip(build_id)
    signoff(folder)
    repos = [fastconv(build_id)] + [
        BUILD / name / "solution/impl/ip/hdl/verilog"
        for name in ("hls_post", "hls_gate64_8qb_05", "hls_spatial64")]
    return {"build_id": build_id, "sources": source_hashes(),
            "ip": {key: value for repo in repos for key, value in rtl_hashes(repo).items()},
            "artifacts": {name: digest(folder / name) for name in ARTIFACTS}}


def verify_cosim(build_id):
    build = BUILD / build_id
    sim = BUILD / f"{build_id}_stem/solution/sim/verilog"
    log = build / "stem_cosim.log"
    require(read(build / "cosim_inputs.json") == {
        "sources": source_hashes(), "log": digest(log), "rtl": rtl_hashes(sim)},
        "Stem C/RTL inputs differ from the selected build")
    require("C/RTL co-simulation finished: PASS" in log.read_text(encoding="utf-8", errors="replace"),
            "Stem C/RTL did not pass")
    def normalize(path):
        text = path.read_text(encoding="ascii")
        return re.sub(r"(?m)^// File generated on .*\n", "", text)
    names = set(CORE) | {p.name for p in fastconv(build_id).glob("load_rgb_windows*.v")}
    for name in sorted(names):
        require(normalize(sim / name) == normalize(fastconv(build_id) / name),
                f"C/RTL and implementation IP differ: {name}")


def board_gate(package, run):
    manifest = read(package / "manifest.json")
    sha = manifest["sha256"]
    require(bool(manifest.get("version")), "Missing release package metadata")
    for filename, expected in sha.items():
        require(digest(package / filename) == expected, f"Package hash differs: {filename}")
    signoff(package)
    cases = [(run, "smoke", "smoke"), (run, "batch", "batch")]
    cases.extend((run, f"long{i}", "long") for i in range(1, 4))
    batch_inputs = set()
    for folder, tag, mode in cases:
        output = folder / tag
        row = read(output / "performance.json")
        logged_reload = "FRESH_ELF_RESIDENT_RGB" in (output / "program.log").read_text(encoding="utf-8")
        require(row["mode"] == mode and row["package_version"] == manifest["version"]
                and row["system_bit_sha256"] == sha["system.bit"]
                and row["firmware_sha256"] == sha["mobilenet.elf"]
                and bool(row["resident_model_reload"]) == logged_reload
                and row["prefetch_mode"] == 31 and row["extra_fusions"] == 63
                and "DW_PREFETCH,255" in (output / "uart.log").read_text().splitlines()
                and abs(row["fclk_mhz"] - 125) <= 0.02
                and all(row[k] for k in ("line_fused", "stem_fused", "line13_fused", "line18_fused")),
                f"Incorrect artifact, clock or mode: {tag}")
        for key, name in (("weights_sha256", "model/weights.bin"), ("program_sha256", "model/program.bin")):
            require(row[key] == sha[name], f"Wrong DDR model: {tag}")
        if mode in ("batch", "long"):
            require(row["mask_schedule"] == 2 and row["max_inflight"] == 3
                    and row["submitted_frames"] == row["completed_frames"]
                    and row["dropped_frames"] == row["reordered_frames"] == 0, f"Pipeline failure: {tag}")
            batch_inputs.add(row["rgb_sha256"])
        if mode == "smoke":
            require(row["byte_exact_operations"] == 113 and row["byte_exact_frames"] == 1
                    and digest(output / "board_trace.bin") == row["trace_sha256"], f"Smoke failure: {tag}")
        if mode == "batch":
            require(row["byte_exact_frames"] == row["completed_frames"] == 100
                    and [f["input"] for f in read(output / "frames.json")] == list(range(100)),
                    f"Batch failure: {tag}")
        if mode == "long":
            completed, wall = row["completed_frames"], row["wall_us"]
            uart = (output / "uart.log").read_text(encoding="ascii").splitlines()
            crc = [zlib.crc32((output / name).read_bytes()) for name in ("board_logits.bin", "board_masks.bin")]
            require(f"PIPELINE,{completed},{completed},3,0" in uart and f"STRESS,{completed},{wall}" in uart
                    and f'STRESS_LAST,{row["last_frame_index"]},{crc[0]:08X},{crc[1]:08X}' in uart,
                    f"Long run timing or last-frame CRC differs from UART: {tag}")
            rows = list(struct.iter_unpack("<12I", (output / "long_latency_us.bin").read_bytes()))
            require(len(rows) == completed and all(q[0] == i and q[1] == i % 100 for i, q in enumerate(rows))
                    and row["last_frame_index"] == rows[-1][1], f"Long run ordering failed: {tag}")
            require(row["wall_us"] >= 60_000_000
                    and row["rgb_sha256"] == manifest["benchmark_rgb_sha256"]
                    and row["last_frame_byte_exact"]
                    and digest(output / "long_latency_us.bin") == row["latency_sha256"],
                    f"Long run duration, input or correctness mismatch: {tag}")
        if mode != "long":
            for key, name in (("logits_sha256", "board_logits.bin"), ("masks_sha256", "board_masks.bin")):
                require(digest(output / name) == row[key], f"Readback hash differs: {tag}")
    require(len(batch_inputs) == 1, "Batch and long use different input sequences")
    print(f"{manifest['version']} board evidence passed the release gate")


def pack_model(template, model_dir, out_dir, firmware=None, hardware=None):
    template, model_dir, out_dir = Path(template).resolve(), Path(model_dir).resolve(), Path(out_dir).resolve()
    require(template.is_dir() and (template / "manifest.json").is_file(), f"Invalid template package: {template}")
    require(model_dir.is_dir() and (model_dir / "weights.bin").is_file() and (model_dir / "graph.json").is_file(),
            f"Expected weights.bin and graph.json in {model_dir}")
    require(not out_dir.exists(), f"Output package already exists: {out_dir}")
    shutil.copytree(template, out_dir)
    dst_model = out_dir / "model"
    # Verify RGB LUT matches the bitstream-embedded lookup table
    expected_table = (template / "model/rgb_lut.h").read_text(encoding="utf-8").split("=", 1)[1]
    expected_rgb = bytes(map(int, re.findall(r"\b\d+\b", expected_table)))
    new_weights = (model_dir / "weights.bin").read_bytes()
    require(len(expected_rgb) == 768 and new_weights[:768] == expected_rgb,
            "New model RGB LUT differs from the bitstream table")
    for name in ("weights.bin", "graph.json", "program.bin", "program.h", "rgb_lut.h", "framework_parameters.npz"):
        src = model_dir / name
        if src.is_file():
            shutil.copy2(src, dst_model / name)
    graph = read(dst_model / "graph.json")
    if not (dst_model / "program.bin").is_file() or (dst_model / "program.bin").read_bytes() != encode_program(graph):
        export_program(dst_model, graph)
        (dst_model / "graph.json").write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
    if firmware is not None:
        fw_path = Path(firmware).resolve()
        require(fw_path.is_file() and fw_path.read_bytes()[:6] == b"\x7fELF\x01\x01",
                f"Expected a 32-bit little-endian ARM ELF: {fw_path}")
        shutil.copy2(fw_path, out_dir / "mobilenet.elf")
    manifest = read(out_dir / "manifest.json")
    if hardware:
        require(firmware is not None, "Specify the firmware built against this HDF")
        require(hardware.resolve() == (BUILD / hardware.name).resolve(), "Expected fpga/build/<BuildId>")
        require(read(hardware / "build_provenance.json") == build_receipt(hardware.name),
                "Hardware provenance mismatch")
        for name in ARTIFACTS:
            if name != "system.dcp":
                shutil.copy2(hardware / name, out_dir / name)
    if any(digest(dst_model / name) != digest(template / "model" / name)
           for name in ("weights.bin", "program.bin")):
        manifest.pop("benchmark_rgb_sha256", None)
        manifest["bundled_smoke"] = False
        for path in (out_dir / "smoke_test").iterdir():
            path.unlink()
        (out_dir / "QUICKSTART.txt").write_text(
            "Run tools/run_board.py with --baseline and --reference for this model.\n")
        if not (model_dir / "framework_parameters.npz").exists():
            (dst_model / "framework_parameters.npz").unlink(missing_ok=True)
    manifest["sha256"] = {f.relative_to(out_dir).as_posix(): digest(f)
                          for f in sorted(out_dir.rglob("*")) if f.is_file()
                          and f.name not in ("manifest.json", "SHA256SUMS.txt")}
    if "checkpoint_sha256" in graph:
        manifest["model_checkpoint_sha256"] = graph["checkpoint_sha256"]
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    sums = [f"{manifest['sha256'][name]}  {name}" for name in sorted(manifest["sha256"])]
    sums.append(f"{digest(manifest_path)}  manifest.json")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="ascii")
    print(f"Packed model deployment directory at {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("record-ip", "check-ip", "record-build", "record-cosim",
                                           "check-build", "check-board", "pack-model"))
    parser.add_argument("target", nargs="?")
    parser.add_argument("evidence", nargs="*", type=Path)
    parser.add_argument("--template", type=Path, default=ROOT / "release/mobilenetv3-ax7021b")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--firmware", type=Path)
    parser.add_argument("--hardware", type=Path)
    args = parser.parse_args()
    if args.action == "pack-model":
        require(args.model is not None and args.out is not None,
                "pack-model requires --model <ptq_dir> and --out <package_dir>")
        pack_model(args.template, args.model, args.out, args.firmware, args.hardware)
        return
    require(args.target is not None, f"{args.action} requires a target argument")
    if args.action == "check-board":
        require(len(args.evidence) == 1, "Expected a directory with smoke, batch and long1 through long3")
        board_gate(Path(args.target), *args.evidence)
        return
    build_id = args.target
    require(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]+", build_id), "Invalid build ID")
    build = BUILD / build_id
    if args.action == "record-ip":
        path, record = ip_record(build_id)
        write_new(path, record)
    elif args.action == "check-ip":
        check_ip(build_id)
    elif args.action == "record-build":
        with ZipFile(build / "system.hdf") as hdf:
            require(hdf.read("system.bit") == (build / "system.bit").read_bytes(),
                    "HDF embeds a different bitstream")
            with (build / "ps7_init.tcl").open("xb") as init:
                init.write(hdf.read("ps7_init.tcl"))
        write_new(build / "build_provenance.json", build_receipt(build_id))
    elif args.action == "record-cosim":
        log = build / "stem_cosim.log"
        sim = BUILD / f"{build_id}_stem/solution/sim/verilog"
        write_new(build / "cosim_inputs.json", {
            "sources": source_hashes(), "log": digest(log), "rtl": rtl_hashes(sim)})
        verify_cosim(build_id)
    else:
        require(read(build / "build_provenance.json") == build_receipt(build_id), "Build provenance mismatch")
        verify_cosim(build_id)


if __name__ == "__main__":
    main()
