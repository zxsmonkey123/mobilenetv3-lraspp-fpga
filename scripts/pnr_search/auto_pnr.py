"""Run the offline Vivado 2018.3 place-and-route search."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from threading import Lock


TCL = Path(__file__).resolve().with_name("run_pnr.tcl")
SPACE = {
    "opt": ["Explore", "ExploreWithRemap", "ExploreArea"],
    "place": ["Explore", "ExtraNetDelay_high", "ExtraPostPlacementOpt",
              "AltSpreadLogic_high", "WLDrivenBlockPlacement"],
    "phys": ["AggressiveExplore", "AggressiveFanoutOpt", "AlternateFlowWithRetiming"],
    "route": ["Explore", "MoreGlobalIterations", "AggressiveExplore", "HigherDelayCost"],
    "over_ns": [0.0, 0.05, 0.10, 0.15],
    "post_route_iters": [1, 2],
}
RESULT_KEYS = ("WNS", "WHS", "TNS", "CRITICAL_DRC")
ARTIFACTS = ("routed_pass.dcp", "final_timing.rpt", "final_utilization.rpt", "final_drc.rpt")
RESULT_LINE = re.compile(
    r"^RESULT_WNS=(\S+)(?: RESULT_WHS=(\S+) RESULT_TNS=(\S+)"
    r" RESULT_CRITICAL_DRC=(\d+))? PRUNED=([01])\s*$"
)


def run_vivado(vivado, work_dir, log, tcl_args):
    args = [str(vivado), "-mode", "batch", "-nolog", "-nojournal", "-source",
            TCL.as_posix(), "-tclargs", *map(str, tcl_args)]
    if os.name == "nt" and vivado.suffix.lower() in {".bat", ".cmd"}:
        # /s strips the outer quotes. Quote each argument for cmd's batch parser.
        if any(any(char in arg for char in '"%\r\n') for arg in args):
            raise ValueError("Vivado batch arguments cannot contain quotes, percent signs or newlines")
        quoted = " ".join(f'"{arg}"' for arg in args)
        command = f'cmd.exe /d /v:off /s /c "{quoted}"'
    else:
        command = args
    with log.open("wb") as stream:
        completed = subprocess.run(command, cwd=work_dir, stdout=stream, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"Vivado exit code {completed.returncode}. See {log}")


def read_result(log):
    result = None
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            match = RESULT_LINE.fullmatch(line)
            if match:
                result = match.groups()
    if result:
        wns, whs, tns, drc, pruned = result
        setup = float(wns)
        if pruned == "1" and whs is None and math.isfinite(setup):
            return {"PRUNED": True, "place_wns": setup}
        if pruned == "0" and whs is not None:
            metrics = (setup, float(whs), float(tns), int(drc))
            if all(math.isfinite(value) for value in metrics):
                return {"PRUNED": False, **dict(zip(RESULT_KEYS, metrics))}
    raise RuntimeError(f"Missing or invalid Vivado result. See {log}")


def signed_off(row):
    return (row["state"] == "COMPLETE" and row["WNS"] >= 0
            and row["WHS"] >= 0 and row["CRITICAL_DRC"] == 0)


def refresh(study, out):
    fields = ("trial", "state", *SPACE, "PRUNED", "place_wns", *RESULT_KEYS,
              "seconds", "score", "error")
    rows = []
    for trial in study.get_trials(deepcopy=False):
        if not trial.state.is_finished():
            continue
        row = dict.fromkeys(fields)
        row.update(trial=trial.number, state=trial.state.name, score=trial.value,
                   seconds=round(trial.duration.total_seconds(), 3))
        row.update(trial.params)
        row.update(trial.user_attrs.get("result", {}))
        row["error"] = trial.user_attrs.get("error")
        rows.append(row)

    temp = out / "summary.csv.tmp"
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(out / "summary.csv")

    best_pass = max((row for row in rows if signed_off(row)),
                    key=lambda row: (row["score"], -row["trial"]), default=None)
    best_scored = max((row for row in rows if row["state"] == "COMPLETE"),
                      key=lambda row: (row["score"], -row["trial"]), default=None)
    temp = out / "best_result.json.tmp"
    temp.write_text(json.dumps({"best_signed_off": best_pass, "best_scored": best_scored},
                               indent=2) + "\n", encoding="utf-8")
    temp.replace(out / "best_result.json")
    return best_pass


def export_best(best, out, vivado, threads):
    source = out / f"trial_{best['trial']:04d}"
    best_dir = out / "best"
    marker = best_dir / "trial.txt"
    if (marker.is_file() and marker.read_text().strip() == str(best["trial"])
            and all((best_dir / name).is_file() for name in (*ARTIFACTS, "system.bit"))):
        return

    stage = out / f"export_trial_{best['trial']:04d}"
    stage.mkdir(exist_ok=True)
    for name in ARTIFACTS:
        shutil.copy2(source / name, stage / name)
    bitstream = stage / "system.bit"
    bitstream.unlink(missing_ok=True)
    run_vivado(vivado, stage, out / "bitstream.log",
               ("bitstream", stage / "routed_pass.dcp", bitstream, threads))
    if not bitstream.is_file() or bitstream.stat().st_size == 0:
        raise RuntimeError(f"Vivado did not generate {bitstream}")
    (stage / "trial.txt").write_text(f"{best['trial']}\n", encoding="ascii")
    previous = out / "best_previous"
    if best_dir.exists():
        if previous.exists():
            shutil.rmtree(previous)
        best_dir.rename(previous)
    try:
        stage.rename(best_dir)
    except OSError:
        if previous.exists() and not best_dir.exists():
            previous.rename(best_dir)
        raise
    if previous.exists():
        shutil.rmtree(previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vivado", type=Path, default=Path("D:/Xilinx/Vivado/2018.3/bin/vivado.bat"))
    parser.add_argument("--dcp", type=Path, default=Path("runs/pnr_search/post_synth.dcp"),
                        help="linked, constrained 125 MHz synthesis checkpoint")
    parser.add_argument("--trials", type=int, default=2, help="total finished trials in this study")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("runs/pnr_search"))
    args = parser.parse_args()
    if min(args.trials, args.jobs, args.threads) < 1:
        parser.error("--trials, --jobs and --threads must be positive")
    vivado, dcp, out = (path.resolve() for path in (args.vivado, args.dcp, args.out))
    for path in (vivado, dcp):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    try:
        import optuna
    except ModuleNotFoundError as exc:
        if exc.name != "optuna":
            raise
        parser.error("Install Optuna with: python -m pip install optuna")

    out.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name="ax7021b_125mhz", storage=f"sqlite:///{(out / 'study.db').as_posix()}",
        sampler=optuna.samplers.TPESampler(), direction="maximize", load_if_exists=True,
    )
    with dcp.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if study.user_attrs.get("dcp_sha256", digest) != digest:
        parser.error("Checkpoint differs from the study input. Choose a separate --out.")
    study.set_user_attr("dcp_sha256", digest)
    refresh_lock = Lock()

    def objective(trial):
        params = {key: trial.suggest_categorical(key, values) for key, values in SPACE.items()}
        trial_dir = out / f"trial_{trial.number:04d}"
        trial_dir.mkdir()
        log = trial_dir / "vivado.log"
        try:
            run_vivado(vivado, trial_dir, log,
                       (dcp, trial_dir, params["opt"], params["place"], params["phys"],
                        params["route"], params["over_ns"], params["post_route_iters"], args.threads))
            result = read_result(log)
        except (OSError, RuntimeError, ValueError) as exc:
            trial.set_user_attr("error", str(exc))
            raise
        trial.set_user_attr("result", result)
        if result["PRUNED"]:
            raise optuna.TrialPruned(f"Placed WNS {result['place_wns']} ns")
        score = result["WNS"] + 0.02 * result["TNS"]
        if result["WHS"] < 0 or result["CRITICAL_DRC"] > 0:
            score -= 1000 * (1 + abs(min(0, result["WHS"])) + result["CRITICAL_DRC"])
        return score

    def on_trial_end(current_study, _trial):
        with refresh_lock:
            refresh(current_study, out)

    finished = sum(trial.state.is_finished() for trial in study.get_trials(deepcopy=False))
    try:
        study.optimize(objective, n_trials=max(0, args.trials - finished),
                       n_jobs=args.jobs, callbacks=[on_trial_end])
    finally:
        best = refresh(study, out)
    if best is None:
        print("No trial met signoff. See summary.csv and the per-trial logs.")
    else:
        export_best(best, out, vivado, args.threads)
        print(f"Signed-off trial {best['trial']} exported to {out / 'best'}")


if __name__ == "__main__":
    main()
