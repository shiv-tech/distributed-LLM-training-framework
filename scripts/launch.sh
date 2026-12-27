#!/usr/bin/env bash
set -euo pipefail
# Single-host defaults. For multiple hosts all agents need the same ID and rendezvous endpoint.
config=${1:-configs/gloo.toml}
if (( $# )); then shift; fi
nodes=${NNODES:-1}
workers=${NPROC_PER_NODE:-2}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
if [[ "$nodes" == "1" ]]; then
    rendezvous=(--standalone)
else
    : "${RDZV_ENDPOINT:?Set host:port reachable from all hosts}"
    : "${RDZV_ID:?Use a unique shared job ID}"
    rendezvous=(--rdzv-backend=c10d --rdzv-endpoint="$RDZV_ENDPOINT" --rdzv-id="$RDZV_ID")
fi
exec torchrun "${rendezvous[@]}" --nnodes="$nodes" --nproc-per-node="$workers" \
    --max-restarts="${MAX_RESTARTS:-2}" --module titantrain train --config "$config" --resume "$@"
