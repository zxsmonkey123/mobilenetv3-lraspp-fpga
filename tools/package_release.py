"""Bind pipelined stem build inputs to the tested artifacts and validate a release run."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
from tempfile import TemporaryDirectory
import zlib
from zipfile import ZipFile

from program_binary import encode_program, validate_layout, validate_weights

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "fpga/build"
ARTIFACTS = ("system.bit", "system.hdf", "system.dcp", "ps7_init.tcl", "acceptance.txt", "signoff_pass.txt")
CORE = ("compute_conv.v", "point_mul.v", "requant_u8.v", "write_pointwise.v", "load_rgb_windows.v")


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
    raw = log.read_bytes()
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    require("C/RTL co-simulation finished: PASS" in raw.decode(encoding, errors="replace"),
            "Stem C/RTL did not pass")
    def normalize(path):
        text = path.read_text(encoding="ascii")
        return re.sub(r"(?m)^// File generated on .*\n", "", text)
    names = set(CORE) | {p.name for p in fastconv(build_id).glob("load_rgb_windows*.v")}
    for name in sorted(names):
        require(normalize(sim / name) == normalize(fastconv(build_id) / name),
                f"C/RTL and implementation IP differ: {name}")


def board_gate(package, run, reload_run):
    manifest = read(package / "manifest.json")
    sha = manifest["sha256"]
    require(bool(manifest.get("version")), "Missing release package metadata")
    for filename, expected in sha.items():
        require(digest(package / filename) == expected, f"Package hash differs: {filename}")
    signoff(package)
    cases = [(run, "candidate_smoke", "smoke"), (run, "fixed100_01", "batch"),
             (run, "fixed100_02", "batch"), (run, "candidate_long", "long"),
             (reload_run, "resident_smoke", "smoke"), (reload_run, "reload_perturbed", "smoke"),
             (reload_run, "reload_frozen", "smoke")]
    batch_inputs = set()
    for folder, tag, mode in cases:
        output = folder / tag
        row = read(output / "performance.json")
        logged_reload = "RESIDENT_ELF_RESTART" in (output / "program.log").read_text(encoding="utf-8")
        require(row["mode"] == mode and row["package_version"] == manifest["version"]
                and row["system_bit_sha256"] == sha["system.bit"]
                and row["firmware_sha256"] == sha["mobilenet.elf"]
                and bool(row["resident_model_reload"]) == logged_reload == tag.startswith("reload_")
                and abs(row["fclk_mhz"] - 125) <= 0.02
                and all(row[k] for k in ("line_fused", "stem_fused", "line13_fused", "line18_fused")),
                f"Incorrect artifact, clock or mode: {tag}")
        for key, name in (("weights_sha256", "model/weights.bin"), ("program_sha256", "model/program.bin")):
            require((row[key] == sha[name]) == (tag != "reload_perturbed"), f"Wrong DDR model: {tag}")
        if mode in ("batch", "long"):
            require(row["mask_schedule"] == 2 and row["max_inflight"] == 2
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
            require(f"PIPELINE,{completed},{completed},2,0" in uart and f"STRESS,{completed},{wall}" in uart
                    and f'STRESS_LAST,{row["last_frame_index"]},{crc[0]:08X},{crc[1]:08X}' in uart,
                    f"Long run timing or last-frame CRC differs from UART: {tag}")
            rows = list(struct.iter_unpack("<12I", (output / "long_latency_us.bin").read_bytes()))
            require(len(rows) == completed and all(q[0] == i and q[1] == i % 100 for i, q in enumerate(rows))
                    and row["last_frame_index"] == rows[-1][1], f"Long run ordering failed: {tag}")
            require(row["wall_us"] >= 60_000_000
                    and row["completed_frames"] * 1_000_000 >= 30 * row["wall_us"]
                    and row["last_frame_byte_exact"]
                    and digest(output / "long_latency_us.bin") == row["latency_sha256"],
                    f"Long run below the 30 FPS or correctness threshold: {tag}")
        if mode != "long":
            for key, name in (("logits_sha256", "board_logits.bin"), ("masks_sha256", "board_masks.bin")):
                require(digest(output / name) == row[key], f"Readback hash differs: {tag}")
    require(len(batch_inputs) == 1, "Batch and long use different input sequences")
    print(f"{manifest['version']} board evidence passed the release gate")


def prepare_smoke(baseline, reference, graph):
    rgb_path = baseline / "sample_rgb.bin"
    samples = read(baseline / "samples.json")
    report = read(reference / "int8_metrics.json")
    require(digest(rgb_path) == report["rgb_sha256"] == samples["rgb_sha256"]
            and report["weights_sha256"] == graph["weights_sha256"]
            and report.get("program_sha256") == graph["program_sha256"],
            "Smoke input or reference does not match the model program; rerun evaluate_int8.py")
    with rgb_path.open("rb") as stream:
        rgb = stream.read(320 * 576 * 3)
    require(len(rgb) == 320 * 576 * 3 and samples["frames"], "Missing first smoke RGB frame")
    files = {"expected_logits.bin": reference / "single_logits.bin",
             "expected_mask.bin": reference / "single_mask.bin",
             "fixed_trace.bin": reference / "fixed_trace.bin",
             "trace_layout.json": reference / "trace_layout.json"}
    layout = read(files["trace_layout.json"])
    require(files["expected_logits.bin"].stat().st_size == 40 * 72 * 4
            and files["expected_mask.bin"].stat().st_size == 320 * 576
            and len(layout) == len(graph["ops"])
            and sum(row["bytes"] for row in layout) == files["fixed_trace.bin"].stat().st_size,
            "Smoke reference dimensions differ from the model")
    for path in files.values():
        expected = report.get("output_hashes", {}).get(path.name)
        require(expected is None or digest(path) == expected, f"Smoke reference hash differs: {path}")
    return rgb, {"rgb_sha256": hashlib.sha256(rgb).hexdigest(), "frames": samples["frames"][:1]}, files


def pack_model(template, model_dir, out_dir, firmware=None, baseline=None, reference=None):
    template, model_dir, out_dir = Path(template).resolve(), Path(model_dir).resolve(), Path(out_dir).resolve()
    require(not out_dir.exists() and not out_dir.is_relative_to(template),
            f"Choose a new output outside the template package: {out_dir}")
    require((baseline is None) == (reference is None), "Supply --baseline and --reference together")
    manifest = read(template / "manifest.json")
    for name, expected in manifest["sha256"].items():
        require(digest(template / name) == expected, f"Template package hash differs: {name}")
    graph = read(model_dir / "graph.json")
    if manifest.get("dynamic_activation_lut"):
        validate_layout(graph, line_fused=manifest.get("default_line_fused", False))
    weights = model_dir / "weights.bin"
    validate_weights(weights, graph)
    program = encode_program(graph)
    graph["program_sha256"] = hashlib.sha256(program).hexdigest()
    table = (template / "model/rgb_lut.h").read_text(encoding="utf-8").split("=", 1)[1]
    expected_rgb = bytes(map(int, re.findall(r"\b\d+\b", table)))
    with weights.open("rb") as stream:
        require(len(expected_rgb) == 768 and stream.read(768) == expected_rgb,
                "New model RGB LUT differs from the bitstream table")
    changed = (graph["weights_sha256"] != manifest["sha256"]["model/weights.bin"]
               or graph["program_sha256"] != manifest["sha256"]["model/program.bin"])
    require(not changed or reference is not None,
            "Changed weights or program require --baseline and --reference for the bundled smoke test")
    smoke = prepare_smoke(Path(baseline), Path(reference), graph) if reference is not None else None
    if firmware is not None:
        firmware = Path(firmware).resolve()
        with firmware.open("rb") as stream:
            elf = stream.read(52)
        require(len(elf) == 52 and elf[:6] == b"\x7fELF\x01\x01" and struct.unpack_from("<H", elf, 18)[0] == 40,
                f"Expected a 32-bit little-endian ARM ELF: {firmware}")

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir.parent, prefix=".pack-model-") as work:
        staged = Path(work) / "package"
        shutil.copytree(template, staged)
        dst_model = staged / "model"
        shutil.copy2(weights, dst_model / "weights.bin")
        (dst_model / "program.bin").write_bytes(program)
        (dst_model / "graph.json").write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
        optional = ("model/program.h", "model/framework_parameters.npz")
        for name in optional:
            src = model_dir / Path(name).name
            if src.is_file():
                shutil.copy2(src, staged / name)
            elif changed:
                (staged / name).unlink(missing_ok=True)
                manifest["sha256"].pop(name, None)
        if smoke is not None:
            rgb, samples, files = smoke
            folder = staged / "smoke_test"
            (folder / "sample_rgb.bin").write_bytes(rgb)
            (folder / "samples.json").write_text(json.dumps(samples, indent=2) + "\n", encoding="utf-8")
            for name, path in files.items():
                shutil.copy2(path, folder / name)
            fixed = {"weights_sha256": graph["weights_sha256"], "program_sha256": graph["program_sha256"],
                     "rgb_sha256": samples["rgb_sha256"]}
            (folder / "int8_metrics.json").write_text(json.dumps(fixed, indent=2) + "\n", encoding="utf-8")
            manifest["bundled_smoke"] = "First frame of supplied C fixed-point reference"
        if firmware is not None:
            shutil.copy2(firmware, staged / "mobilenet.elf")
        if "checkpoint_sha256" in graph:
            manifest["model_checkpoint_sha256"] = graph["checkpoint_sha256"]
        elif changed:
            manifest.pop("model_checkpoint_sha256", None)
        names = set(manifest["sha256"]) | {name for name in optional if (staged / name).is_file()}
        manifest["sha256"] = {name: digest(staged / name) for name in sorted(names)}
        manifest_path = staged / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        sums = [f"{value}  {name}" for name, value in manifest["sha256"].items()]
        sums.append(f"{digest(manifest_path)}  manifest.json")
        (staged / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="ascii")
        staged.rename(out_dir)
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
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.action == "pack-model":
        require(args.model is not None and args.out is not None,
                "pack-model requires --model <ptq_dir> and --out <package_dir>")
        pack_model(args.template, args.model, args.out, args.firmware, args.baseline, args.reference)
        return
    require(args.target is not None, f"{args.action} requires a target argument")
    if args.action == "check-board":
        require(len(args.evidence) == 2, "Expected board run and resident reload evidence directories")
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
