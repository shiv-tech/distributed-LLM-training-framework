#!/usr/bin/env bash
set -euo pipefail
root="${1:-runs/benchmarks}"
mkdir -p "$root"
python -m titantrain doctor > "$root/hardware.json"
python -m titantrain bench kernels --out "$root/reference.json"
python -m titantrain bench precision -c configs/debug.toml --repeats 6 --out "$root/precision.json"
python -m titantrain bench training -c configs/debug.toml --out "$root/training.json"
if python -c 'import torch; raise SystemExit(not torch.cuda.is_available())'; then
  python -m titantrain bench kernels --backend triton --out "$root/triton.json"
  python -m titantrain bench kernels --backend triton --backward --out "$root/triton-backward.json"
  python -m titantrain bench kernels --backend triton --ops add,rms_norm,gelu --graph --out "$root/replay.json"
  python -m titantrain bench training -c configs/gpu.toml --warmup 4 --out "$root/triton-training.json"
  python -m titantrain bench training -c configs/gpu.toml --warmup 4 --set train.cuda_graph=true --out "$root/triton-graph-training.json"
  if python -c 'import _titantrain_cuda' 2>/dev/null; then
    python -m titantrain bench kernels --backend native --out "$root/native.json"
    python -m titantrain bench kernels --backend native --backward --out "$root/native-backward.json"
  fi
fi
if [[ -n "${NPROC_PER_NODE:-}" ]]; then
  torchrun --standalone --nproc-per-node="$NPROC_PER_NODE" --module titantrain bench comm --out "$root/comm.json"
fi
