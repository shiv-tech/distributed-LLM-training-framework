#!/usr/bin/env bash
# Shared agent setup for training, membership tests and custom Python entry points.
set -euo pipefail
nodes=${NNODES:-1}
workers=${NPROC_PER_NODE:-2}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
if [[ "$nodes" == "1" ]]; then
    rendezvous=(--standalone)
else
    : "${RDZV_ENDPOINT:?Set host:port reachable from all hosts}"
    : "${RDZV_ID:?Use a unique shared job ID}"
    rendezvous=(--rdzv-backend=c10d --rdzv-endpoint="$RDZV_ENDPOINT" --rdzv-id="$RDZV_ID")
    if [[ "$nodes" == *:* ]]; then
        # New agents need the current round's MASTER_ADDR and MASTER_PORT. Existing agents
        # may otherwise reuse a TCPStore cached in a previous, smaller worker group.
        export TORCH_DISABLE_SHARE_RDZV_TCP_STORE=${TORCH_DISABLE_SHARE_RDZV_TCP_STORE:-1}
    fi
    if [[ -n "${RDZV_CONF:-}" ]]; then rendezvous+=(--rdzv-conf="$RDZV_CONF"); fi
fi
exec torchrun "${rendezvous[@]}" --nnodes="$nodes" --nproc-per-node="$workers" \
    --max-restarts="${MAX_RESTARTS:-2}" "$@"
