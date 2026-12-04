#!/usr/bin/env bash
set -euo pipefail

project=$1
python=$2
run=$3
bundle="$run/program"
config="$bundle/pedestrian_sampling.yaml"

cd "$project"
mkdir -p "$run/logs"
exec 9>"$project/training_results/.pedestrian_sampling_gpu.lock"
flock -n 9 || { echo 'A pedestrian sampling trial already holds the GPU lock.' >&2; exit 1; }

export PYTHONPATH="$bundle:$project${PYTHONPATH:+:$PYTHONPATH}"
exec >>"$run/logs/run.log" 2>&1
printf 'Launch %s\n' "$(date -Is)"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total \
    --format=csv -l 10 9>&- >>"$run/logs/gpu.csv" 2>&1 &
monitor=$!
trap 'rc=$?; kill "$monitor" 2>/dev/null || :; printf "RUN_EXIT=%s at %s\n" "$rc" "$(date -Is)"' EXIT

for strategy in A B D; do
    smoke="$run/smoke_$strategy"
    if [[ ! -s "$smoke/smoke.json" ]]; then
        mkdir -p "$smoke"
        attempt=$(mktemp -d "$smoke/attempt.XXXXXXXX")
        printf 'GPU smoke %s\n' "$strategy"
        "$python" -B -P -u -m tools.train_pedestrian_sampling --config "$config" \
            --strategy "$strategy" --out "$attempt/batch" --smoke 2>&1 | tee -a "$smoke/smoke.log"
        cp "$attempt/batch/smoke.json" "$smoke/smoke.json.tmp"
        mv "$smoke/smoke.json.tmp" "$smoke/smoke.json"
    fi
done

for strategy in A B D; do
    out="$run/$strategy"
    if [[ -f "$out/COMPLETE" ]]; then
        printf 'Strategy %s already complete\n' "$strategy"
        continue
    fi
    mkdir -p "$out/logs"
    printf 'Train or resume strategy %s\n' "$strategy"
    "$python" -B -P -u -m tools.train_pedestrian_sampling --config "$config" \
        --strategy "$strategy" --out "$out" --smoke-report "$run/smoke_$strategy/smoke.json" \
        2>&1 | tee -a "$out/logs/train.log"
    "$python" -B -P -u -m tools.evaluate_semisup --out "$out" 2>&1 | tee -a "$out/logs/train.log"
    touch "$out/COMPLETE"
done

printf 'All three strategies completed.\n'
