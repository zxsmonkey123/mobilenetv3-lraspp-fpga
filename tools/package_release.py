"""Bind pipelined stem build inputs to the tested artifacts and validate a release run."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import zlib
from zipfile import ZipFile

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
    require("C/RTL co-simulation finished: PASS" in log.read_text(encoding="utf-8", errors="replace"),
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("record-ip", "check-ip", "record-build", "record-cosim",
                                           "check-build", "check-board"))
    parser.add_argument("target")
    parser.add_argument("evidence", nargs="*", type=Path)
    args = parser.parse_args()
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
