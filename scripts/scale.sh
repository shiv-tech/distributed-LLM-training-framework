#!/usr/bin/env bash
# On one host, compare fixed global batches across a list of data-parallel world sizes.
set -euo pipefail
root=${1:-runs/scaling}
if (( $# )); then shift; fi
if (( ! $# )); then set -- 1 2; fi
config=${CONFIG:-configs/debug.toml}
batch=${GLOBAL_BATCH:-8}
mkdir -p "$root"
reports=()
for world in "$@"; do
  [[ $world =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive world size" >&2; exit 2; }
  report="$root/dp-$world.json"
  args=(bench training -c "$config" --set "parallel.dp=$world" --set "train.global_batch=$batch"
        --set "train.device=${DEVICE:-auto}" --warmup "${WARMUP:-3}" --repeats "${REPEATS:-10}" --out "$report")
  if [[ $world == 1 ]]; then
    python -m titantrain "${args[@]}"
  else
    torchrun --standalone --nproc-per-node="$world" --module titantrain "${args[@]}"
  fi
  reports+=("$report")
done
if (( ${#reports[@]} > 1 )); then
  python "$(dirname "$0")/compare_runs.py" "${reports[@]}" | tee "$root/comparison.json"
fi
