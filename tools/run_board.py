"""Program the AX7021B over JTAG, verify its DDR outputs and record board timing."""
import argparse
import errno
import msvcrt
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import serial
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACKAGE = ROOT / "release/mobilenetv3-ax7021b-v1.1"
DEFAULT_XSCT = Path("D:/Xilinx/SDK/2018.3/bin/xsct.bat")
RGB_BYTES = 320 * 576 * 3
LOGIT_BYTES = 40 * 72 * 4
MASK_BYTES = 320 * 576
FRAME_FIELDS = ("input", "end_to_end", "dma", "rgb_lookup", "conv_axi_ddr", "conv_cache",
                "activation_lut", "global_pool", "channel_gate", "internal_resize",
                "residual_and_fusion", "postprocess_and_output")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def report(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def xsct(executable, script, args, log, timeout):
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run([str(executable), str(ROOT / "scripts" / script), *map(str, args)],
                       cwd=ROOT,
                       stdout=stream, stderr=subprocess.STDOUT, timeout=timeout, check=True)
    return log.read_text(encoding="utf-8", errors="replace")


def summary(us):
    us = np.sort(np.asarray(us))
    return dict(mean_ms=float(us.mean()/1000), p50_ms=float(us[(len(us)*50+99)//100-1]/1000),
                p95_ms=float(us[(len(us)*95+99)//100-1]/1000), max_ms=float(us[-1]/1000))


def verify(actual, expected, label):
    if len(actual) != len(expected):
        raise RuntimeError(f"{label}: got {len(actual)} bytes, expected {len(expected)}")
    if actual != expected:
        pos = next(i for i,(a,b) in enumerate(zip(actual,expected)) if a != b)
        raise RuntimeError(f"{label}: first differing byte {pos}: {actual[pos]} vs {expected[pos]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument("--xsct", type=Path, default=DEFAULT_XSCT)
    parser.add_argument("--port", default="COM5")
    parser.add_argument("--mode", choices=("smoke", "batch", "long"), default="smoke")
    parser.add_argument("--no-line-fused", action="store_true", help="Disable op 10 to 11 fusion")
    parser.add_argument("--serial", action="store_true", help="Disable asynchronous scheduling")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify-package", action="store_true")
    args = parser.parse_args()
    build = args.package.resolve()
    manifest = load(build / "manifest.json")
    for name, expected in manifest["sha256"].items():
        if sha(build / name) != expected:
            raise RuntimeError(f"{name} differs from the release manifest")
    dynamic = manifest.get("dynamic_activation_lut", False)
    if dynamic:
        table = (build/"model/rgb_lut.h").read_text(encoding="utf-8").split("=",1)[1]
        expected_rgb = bytes(map(int, re.findall(r"\b\d+\b", table)))
        with (build/"model/weights.bin").open("rb") as weights:
            if len(expected_rgb) != 768 or weights.read(768) != expected_rgb:
                raise ValueError("Input RGB LUT differs from the bitstream table")
    if args.verify_package:
        print(f"Verified {len(manifest['sha256'])} files in {build}")
        return
    if args.out is None:
        parser.error("--out is required for a board run")
    if bool(args.baseline) != bool(args.reference):
        parser.error("--baseline and --reference must be supplied together")
    bundled_smoke = args.baseline is None
    if bundled_smoke and args.mode != "smoke":
        parser.error("Batch and long modes require --baseline and --reference")
    if bundled_smoke:
        args.baseline = args.reference = build / "smoke_test"
    args.out = args.out.resolve()
    args.xsct = args.xsct.resolve()
    if not args.xsct.is_file():
        parser.error(f"XSCT executable not found: {args.xsct}")
    args.variant = "post_fusedrom"
    args.firmware = manifest["firmware"]
    line_fused = bool(manifest.get("default_line_fused")) and not args.no_line_fused
    candidate = True
    schedule = 0 if args.serial else 2
    acceptance = dict(line.split("=", 1) for line in (build / "acceptance.txt").read_text().splitlines())
    signed = dict(line.split("=", 1) for line in (build / "signoff_pass.txt").read_text().splitlines())
    for timing in (acceptance, signed):
        if min(float(timing[name]) for name in ("WNS_ns", "WHS_ns")) < 0:
            raise ValueError("Negative setup or hold margin")
    if int(signed["critical_drc"]):
        raise ValueError("Independent timing signoff failed")
    firmware = build / "model"
    graph = load(firmware/"graph.json")
    samples = load(args.baseline/"samples.json")
    rgb = args.baseline.resolve()/"sample_rgb.bin"
    if sha(rgb) != samples["rgb_sha256"] or sha(firmware/"weights.bin") != graph["weights_sha256"]:
        raise ValueError("RGB or weight hash differs from its manifest")
    fixed_report = load(args.reference/"int8_metrics.json")
    if (fixed_report["weights_sha256"] != graph["weights_sha256"] or
            fixed_report["rgb_sha256"] != samples["rgb_sha256"]):
        raise ValueError("Reference, package and input versions differ")
    args.out.mkdir(parents=True, exist_ok=False)
    mode = {"smoke":0, "batch":1, "long":2}[args.mode]
    count = 1 if not mode else len(samples["frames"])
    if not mode:
        rgb = args.out/"single_rgb.bin"
        with (args.baseline/"sample_rgb.bin").open("rb") as stream:
            rgb.write_bytes(stream.read(RGB_BYTES))
    crc = zlib.crc32((firmware/"weights.bin").read_bytes())
    frames, op_records = [], []
    line_mode, layer_counters = None, []
    trace_bytes = stress_count = wall_us = 0
    stress_last = conv_split = None
    dw_reads = []
    dw_phases = []
    conv_rows = []
    pool_writer = None
    pool_fused = None
    pipeline = None
    pointwise_rows = []
    classifier_rows = []
    with serial.Serial(args.port, 115200, timeout=0.5) as uart, (args.out/"uart.log").open("wb") as uart_log:
        uart.reset_input_buffer()
        program_args = [build, mode, count, rgb, hex(crc), schedule, int(line_fused)]
        program = xsct(args.xsct, "program_board.tcl", program_args,
                       args.out/"program.log", 420)
        if "JTAG_STARTED" not in program:
            raise RuntimeError("XSCT did not acknowledge program start")
        deadline = time.monotonic() + (1200 if mode == 2 else 480)
        while time.monotonic() < deadline:
            data = uart.readline()
            if not data:
                continue
            uart_log.write(data)
            uart_log.flush()
            fields = data.decode("ascii",errors="replace").strip().split(",")
            kind = fields[0]
            if kind == "FAIL":
                raise RuntimeError(",".join(fields))
            if kind == "LINE_MODE":
                line_mode = int(fields[1])
            if kind == "LINE":
                layer_counters.append(dict(zip(
                    ("op", "elapsed_us", "pl_cycles", "read_beats", "write_beats"),
                    map(int, fields[1:]), strict=True)))
            if kind == "FRAME":
                parsed = dict(zip(FRAME_FIELDS, map(int,fields[1:-2]),strict=True))
                parsed.update(logit_crc=int(fields[-2],16), mask_crc=int(fields[-1],16))
                frames.append(parsed)
            if kind == "OP":
                op_records.append((int(fields[1]),int(fields[2]),int(fields[3],16)))
            if kind == "TRACE":
                trace_bytes = int(fields[1])
            if kind == "CONV_SPLIT":
                conv_split = {key:int(raw)/1000 for key,raw in zip(
                    ("pointwise","regular_spatial","depthwise"),fields[1:],strict=True)}
            if kind == "DW_READ":
                i, elapsed, beats = map(int, fields[1:])
                dw_reads.append((i, elapsed, beats))
            if kind == "DW_PHASE":
                dw_phases.append(tuple(map(int, fields[1:])))
            if kind == "CONV_OP":
                conv_rows.append(tuple(map(int, fields[1:])))
            if kind == "POOL_WRITER":
                pool_writer = tuple(map(int, fields[1:]))
            if kind == "POOL_FUSED":
                pool_fused = tuple(map(int, fields[1:]))
            if kind == "PW":
                pointwise_rows.append(tuple(map(int, fields[1:])))
            if kind == "PW104":
                classifier_rows.append(tuple(map(int, fields[1:])))
            if kind == "STRESS_LAST":
                stress_last = int(fields[1]),int(fields[2],16),int(fields[3],16)
            if kind == "PIPELINE":
                pipeline = tuple(map(int, fields[1:]))
            if kind == "BATCH":
                if int(fields[1]) != count:
                    raise RuntimeError("Unexpected batch count")
                wall_us = int(fields[2])
            if kind == "STRESS":
                stress_count, wall_us = map(int,fields[1:])
            if kind in ("BOOT","WARMUP","STRESS_PROGRESS","STRESS","BATCH"):
                print(",".join(fields),flush=True)
            if kind == "DONE":
                break
        else:
            raise TimeoutError("Firmware did not report DONE over UART")

    if dynamic and (line_mode not in (0, 1) or
                    [row["op"] for row in layer_counters] != ([10] if line_mode else [10, 11])):
        raise RuntimeError("Missing opt16 fusion mode or layer counters")
    outputs = args.out/"board_logits.bin", args.out/"board_masks.bin"
    extra = args.out/("board_trace.bin" if trace_bytes else "long_latency_us.bin")
    upload = xsct(args.xsct, "read_board.tcl", [count if mode < 2 else 0,*outputs,trace_bytes,stress_count,extra,11 if candidate else 1],
                  args.out/"readback.log", 600)
    match = re.search(r"LIVE_FCLK_MHZ=([0-9.]+)",upload)
    if not match or abs(float(match[1])-float(acceptance["actual_mhz"])) > 0.02:
        raise RuntimeError("Live FCLK differs from implementation")
    result = dict(line_fused=bool(line_mode) if dynamic else line_fused,
                  line_fused_requested=line_fused, last_frame_layer_counters=layer_counters, mode=args.mode, variant=args.variant, firmware=args.firmware, fclk_mhz=float(match[1]), weights_sha256=graph["weights_sha256"],
                  rgb_sha256=sha(rgb), system_bit_sha256=sha(build/"system.bit"),
                  firmware_sha256=sha(build/"mobilenet.elf"),
                  timer_start="resized RGB ready in board DDR", timer_stop="mask ready in board DDR",
                  timer_excludes=["JPEG decode", "PIL resize", "JTAG transfer", "CRC/UART"],
                  latency_percentiles="nearest rank")
    if candidate and mode:
        expected_count = count if mode == 1 else stress_count
        expected_inflight = 2 if schedule else 1
        if pipeline != (expected_count,expected_count,expected_inflight,0):
            raise RuntimeError(f"Invalid pipeline accounting: {pipeline}")
        result.update(async_mask=bool(schedule), mask_schedule=schedule, resident_rgb=False,
                      max_inflight=pipeline[2],
                      submitted_frames=pipeline[0], completed_frames=pipeline[1],
                      dropped_frames=pipeline[3], reordered_frames=0)
    if mode < 2:
        if [f["input"] for f in frames] != list(range(count)):
            raise RuntimeError("Missing or reordered UART frame records")
        logits, masks = (file.read_bytes() for file in outputs)
        expected_names = ("fixed_logits.bin", "fixed_masks.bin")
        if mode == 0:
            expected_names = (("expected_logits.bin", "expected_mask.bin") if bundled_smoke
                              else ("single_logits.bin", "single_mask.bin"))
        if mode == 1:
            expected_outputs = [(args.reference/name).read_bytes() for name in expected_names]
            for index, frame in enumerate(frames):
                mismatch = {}
                for label, actual, expected, size in zip(
                        ("logits","masks"), (logits,masks), expected_outputs,
                        (LOGIT_BYTES,MASK_BYTES), strict=True):
                    start = index*size
                    board = actual[start:start+size]
                    reference = expected[start:start+size]
                    if board != reference:
                        mismatch[label] = dict(uart_crc=frame["logit_crc" if label == "logits" else "mask_crc"],
                                               readback_crc=zlib.crc32(board),
                                               reference_crc=zlib.crc32(reference),
                                               first_differing_byte=next((i for i,(a,b) in enumerate(
                                                   zip(board,reference)) if a!=b), min(len(board),len(reference))))
                if mismatch:
                    report(args.out/"first_mismatch.json", dict(frame_index=index, frame_number=index+1,
                                                               outputs=mismatch))
                    break
        for i,(actual, expected_name,label) in enumerate(zip((logits,masks),expected_names,("logits","masks"))):
            expected_file = args.reference/expected_name
            expected = expected_file.read_bytes()
            if mode == 1 and len(actual) == len(expected) and actual != expected:
                frame_bytes = LOGIT_BYTES if i == 0 else MASK_BYTES
                index = next(index for index in range(count)
                             if actual[index*frame_bytes:(index+1)*frame_bytes]
                             != expected[index*frame_bytes:(index+1)*frame_bytes])
                frame_rgb = args.out/f"mismatch_{index}_rgb.bin"
                try:
                    xsct(args.xsct, "read_input_frame.tcl", [index, frame_rgb],
                         args.out/"mismatch_rgb_readback.log", 90)
                    with rgb.open("rb") as stream:
                        stream.seek(index*RGB_BYTES)
                        expected_rgb_sha = hashlib.sha256(stream.read(RGB_BYTES)).hexdigest()
                    report(args.out/"mismatch_input.json", dict(
                        input_index=index, output=label, expected_rgb_sha256=expected_rgb_sha,
                        board_rgb_sha256=sha(frame_rgb)))
                except (OSError, subprocess.SubprocessError) as error:
                    (args.out/"mismatch_input_error.txt").write_text(str(error), encoding="utf-8")
            verify(actual,expected,label)
            result[label+"_sha256"] = sha(outputs[i])
        for i, frame in enumerate(frames):
            if (zlib.crc32(logits[i*LOGIT_BYTES:(i+1)*LOGIT_BYTES]) != frame["logit_crc"] or
                    zlib.crc32(masks[i*MASK_BYTES:(i+1)*MASK_BYTES]) != frame["mask_crc"]):
                raise RuntimeError(f"UART CRC mismatch at frame {i}")
        result["byte_exact_frames"] = len(frames)
        result["timing_ms"] = {key:summary([f[key] for f in frames]) for key in FRAME_FIELDS[1:]}
        result["fps_from_frame_mean"] = 1000/result["timing_ms"]["end_to_end"]["mean_ms"]
        report(args.out/"frames.json",frames)
        if classifier_rows:
            if [frame for frame, _ in classifier_rows] != list(range(count)):
                raise RuntimeError("Missing or out-of-order classifier timings")
            result["classifier_cbr_0"] = summary([elapsed for _, elapsed in classifier_rows])
        if args.firmware == "direct_profile":
            ids = [i for i, op in enumerate(graph["ops"]) if op.get("kernel") == 1]
            if len(ids) != 44 or [(frame, slot) for frame, slot, _ in pointwise_rows] != [
                (frame, slot) for frame in range(count) for slot in range(len(ids))
            ]:
                raise RuntimeError("Missing or out-of-order pointwise timings")
            result["pointwise_layers"] = [
                dict(op=i, name=graph["ops"][i]["name"],
                     **summary([elapsed for _, index, elapsed in pointwise_rows if index == slot]))
                for slot, i in enumerate(ids)
            ]
            report(args.out/"pointwise_frames.json", pointwise_rows)
        image = Image.frombytes("P",(576,320),masks[:MASK_BYTES])
        image.putpalette([50,54,62,128,64,128,20,100,220,250,55,65] + [0]*756)
        image.save(args.out/"first_board_mask.png")
        if mode == 1:
            result.update(wall_us=wall_us, batch_fps_with_crc_uart=count*1e6/wall_us)
        else:
            actual = extra.read_bytes()
            expected = (args.reference/"fixed_trace.bin").read_bytes()
            layout = load(args.reference/"trace_layout.json")
            for layer, (i,n,crc) in zip(layout,op_records,strict=True):
                begin = layer["offset"]
                end = begin+n
                if i != layer["id"] or n != layer["bytes"] or zlib.crc32(actual[begin:end]) != crc:
                    raise RuntimeError(f"Trace metadata mismatch at op {i}")
                verify(actual[begin:end],expected[begin:end],layer["name"])
            verify(actual,expected,"complete layer trace")
            result.update(byte_exact_operations=len(layout), trace_bytes=trace_bytes,
                          trace_sha256=sha(extra), conv_split_ms=conv_split)
            if args.firmware == "rgb_pair_conv":
                expected = [i for i, op in enumerate(graph["ops"]) if op["kind"] == "CONV"]
                if [op for op, _ in conv_rows] != expected or any(us <= 0 for _, us in conv_rows):
                    raise RuntimeError("Incomplete convolution profile")
                result["convolution_layers"] = [
                    dict(op=op, name=layout[op]["name"], elapsed_us=us)
                    for op, us in conv_rows
                ]
            if os.environ.get("MOBILENET_CONV_EXPERIMENT") in ("poolw", "ptap", "rtap", "a3", "a3dense", "a3dense_slim", "a3dense_reg", "a3dense_packed", "a3m", "a3s", "a28", "a24", "a28q", "a28b", "ab8", "ab4", "ab8q", "ab8b", "ab8m", "ab8s"):
                if not pool_writer or pool_writer[0] != 72 or pool_writer[1] <= 0:
                    raise RuntimeError("Missing pool writer profile")
                result["pool_writer"] = dict(op=pool_writer[0], elapsed_us=pool_writer[1],
                                             write_wait_cycles=pool_writer[2])
            if args.firmware == "rgb_pair_pa" or candidate:
                pools = [op for op in graph["ops"] if op["kind"] == "POOL"]
                total = sum(graph["ops"][op["inputs"][0]]["allocated"] for op in pools)
                if pool_fused != (len(pools), total):
                    raise RuntimeError("Not every pool consumed captured AXI writes")
            if pool_fused is not None:
                result["pool_fused"] = dict(count=pool_fused[0], ddr_read_bytes_avoided=pool_fused[1])
            if os.environ.get("MOBILENET_CONV_EXPERIMENT") in ("dwparity", "pwreg_dwparity", "pwreg_dwstream", "rgb_dw", "poolw", "ptap", "rtap", "a3", "a3dense", "a3dense_slim", "a3dense_reg", "a3dense_packed", "a3m", "a3s", "a28", "a24", "a28q", "a28b", "ab8", "ab4", "ab8q", "ab8b", "ab8m", "ab8s", "rgb_dw_rq2","rqreg", "rqdsp", "pwreg_dwprobe"):
                if [i for i, _, _ in dw_reads] != [72, 82, 93] or any(
                    elapsed <= 0 or beats <= 0 for _, elapsed, beats in dw_reads
                ):
                    raise RuntimeError("Missing dilated depthwise AXI measurements")
                result["dilated_dw"] = [
                    dict(op=i, name=layout[i]["name"], elapsed_ms=elapsed/1000,
                         axi_read_beats=beats, axi_read_bytes=8*beats)
                    for i, elapsed, beats in dw_reads
                ]
            if dw_phases and any(row[3] > 0 for row in dw_phases):
                precise_reads = os.environ.get("MOBILENET_CONV_EXPERIMENT") in ("pwreg_dwstream", "pwreg_dwprobe")
                fields = ("op", "elapsed_us", "read_beats", "dot_cycles", "requant_cycles",
                          "write_loop_cycles", "write_beats",
                          "read_wait_cycles" if precise_reads else "rready_no_rvalid_cycles",
                          "write_wait_cycles")
                result["depthwise_phases"] = [
                    dict(zip(fields, row, strict=True), name=layout[row[0]]["name"])
                    for row in dw_phases
                ]
            elif dw_phases:
                result["depthwise_phase_status"] = "phase registers returned zero"
    else:
        raw = np.fromfile(extra,dtype="<u4")
        times = raw
        if candidate:
            if len(raw) != stress_count*11 or stress_count < 2:
                raise RuntimeError("Incomplete pipeline telemetry")
            sequence, indices, times, intervals, overlap, conv, cache, output, wait, mask, mask_cache = raw.reshape(-1,11).T
            if not (np.array_equal(sequence,np.arange(stress_count)) and
                    np.array_equal(indices,sequence % count) and intervals[0] == 0 and
                    np.all(intervals[1:]) and np.all(overlap <= mask) and
                    (np.any(overlap) if schedule else not np.any(overlap))):
                raise RuntimeError("Invalid pipeline timing or sequence")
            result.update(completion_interval=summary(intervals[1:]), overlap=summary(overlap),
                          conv_axi_ddr=summary(conv), conv_cache=summary(cache),
                          compact_logits_flush=summary(output), padded_logits_copy_bytes_per_frame=0,
                          mask_cache_flush=summary(mask_cache), mask_poll_wait=summary(wait),
                          mask_launch_to_observed_completion=summary(mask),
                          telemetry_columns=["sequence","input","latency_us","interval_us","overlap_us",
                                             "conv_us","cache_us","output_us","wait_us",
                                             "mask_elapsed_us","mask_cache_us"])
        if wall_us < 60_000_000 or len(times) != stress_count or not np.all(times):
            raise RuntimeError("Long run incomplete")
        if stress_last is None or stress_last[0] != (stress_count-1)%count:
            raise RuntimeError("Missing last-frame stress check")
        last, logit_crc, mask_crc = stress_last
        for output,name,stride,expected_crc in zip(outputs,("fixed_logits.bin","fixed_masks.bin"),
                                                   (LOGIT_BYTES,MASK_BYTES),(logit_crc,mask_crc),strict=True):
            with (args.reference/name).open("rb") as ref:
                ref.seek(last*stride)
                verify(output.read_bytes(),ref.read(stride),output.name)
            if zlib.crc32(output.read_bytes()) != expected_crc:
                raise RuntimeError("Long run last-frame CRC differs")
        result.update(stress_frames=stress_count, wall_us=wall_us, last_frame_index=last,
                      last_frame_byte_exact=True,
                      sustained_fps=stress_count*1e6/wall_us,
                      end_to_end=summary(times), latency_sha256=sha(extra))
    report(args.out/"performance.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__":
    # The JTAG resets and DDR readbacks of each run must have exclusive board access.
    if "--verify-package" in sys.argv:
        main()
        raise SystemExit(0)
    lock_path = Path(os.environ.get("MOBILENET_BOARD_LOCK", ROOT / "evidence" / "board.lock"))
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        while True:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
                break
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EDEADLK):
                    raise
        try:
            main()
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)






