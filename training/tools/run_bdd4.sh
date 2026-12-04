#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
python=/root/miniconda3/envs/vltseg/bin/python
base="$PWD/training_results"
default_profiles=(baseline aug_geometry aug_color rare_crop rare_weighted rare_dice rare_ped_dice)

usage() {
    echo "Usage: bash tools/run_bdd4.sh {start|resume|status|logs|stop} RUN_ID [profiles for start]" >&2
    exit 2
}

session_exists() {
    screen -ls "$session" | awk -v session="$session" '
        $1 ~ /^[0-9]+\./ { name=$1; sub(/^[0-9]+\./, "", name); if (name==session) found=1 }
        END { exit !found }
    '
}

[ "$#" -ge 2 ] || usage
action=$1
id=$2
shift 2
[[ "$id" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,50}$ ]] || usage
out="$base/$id"
session="bdd4-$id"
script="$PWD/tools/run_bdd4.sh"
if [ "$action" != start ] && [ "$#" -ne 0 ]; then
    usage
fi

case "$action" in
    start)
        if [ "$#" -eq 0 ]; then
            set -- "${default_profiles[@]}"
        fi
        for profile in "$@"; do
            case "$profile" in
                baseline|aug_geometry|aug_color|rare_crop|rare_weighted|rare_dice|rare_ped_dice) ;;
                *) echo "Unknown profile: $profile" >&2; exit 2 ;;
            esac
        done
        mkdir -p -- "$base"
        mkdir -- "$out"
        printf '%s\n' "$@" > "$out/profiles.txt"
        screen -dmS "$session" bash "$script" run "$id"
        printf 'Launched %s. Log: %s/train.log\n' "$session" "$out"
        ;;
    resume)
        [ -f "$out/profiles.txt" ] || { echo "Unknown run: $id" >&2; exit 2; }
        [ ! -f "$out/.complete" ] || { echo "Run already complete: $out"; exit; }
        ! session_exists || { echo "Run already active: $session" >&2; exit 1; }
        screen -dmS "$session" bash "$script" run "$id"
        printf 'Resumed %s. Log: %s/train.log\n' "$session" "$out"
        ;;
    status)
        [ -f "$out/profiles.txt" ] || { echo "Unknown run: $id" >&2; exit 2; }
        if session_exists; then echo "screen: active ($session)"; else echo 'screen: inactive'; fi
        while IFS= read -r profile; do
            exp="$out/$profile"
            if [ -f "$exp/.complete" ]; then state=complete
            elif [ -f "$exp/last.pt" ]; then state=resumable
            elif [ -d "$exp" ]; then state=started
            else state=queued
            fi
            printf '%-18s %s\n' "$profile" "$state"
        done < "$out/profiles.txt"
        if [ -f "$out/.complete" ]; then echo "Report complete: $out/metrics/comparison.tsv"; fi
        if [ -f "$out/train.log" ]; then tail -n 12 -- "$out/train.log"; fi
        ;;
    logs)
        [ -f "$out/profiles.txt" ] || { echo "Unknown run: $id" >&2; exit 2; }
        tail -n 40 -F -- "$out/train.log"
        ;;
    stop)
        session_exists || { echo "No active session: $session"; exit; }
        screen -S "$session" -X stuff $'\003'
        echo "Sent Ctrl+C to $session. Run status to verify it has stopped."
        ;;
    run)
        [ -f "$out/profiles.txt" ] || usage
        exec >> "$out/train.log" 2>&1
        exec 9>"$base/.gpu.lock"
        flock -n 9 || { echo 'Another BDD4 run holds the GPU lock. Resume when it is free.'; exit 1; }
        trap 'echo "Interrupted. Resume from the last completed epoch."; exit 130' INT
        printf '\n=== %s started %s ===\n' "$(date -Is)" "$id"
        while IFS= read -r profile; do
            exp="$out/$profile"
            if [ -f "$exp/.complete" ]; then continue; fi
            args=()
            if [ -f "$exp/last.pt" ]; then
                args+=(--resume)
            elif [ -d "$exp" ]; then
                mv -- "$exp" "$exp.interrupted.$(date -u +%Y%m%dT%H%M%S.%NZ)"
            fi
            printf '\n--- %s ---\n' "$profile"
            "$python" -B -u -m tools.train_bdd4 "$profile" --out "$exp" "${args[@]}"
            touch -- "$exp/.complete"
        done < "$out/profiles.txt"
        "$python" -B -u -m tools.report_bdd4 "$out"
        touch -- "$out/.complete"
        printf '\n=== %s completed %s ===\n' "$(date -Is)" "$id"
        ;;
    *) usage ;;
esac

