#!/usr/bin/env bash
set -euo pipefail
mkdir -p runs/profiles
output=${RUN_DIR:-runs/profiles/${1:-systems}-$(date -u +%Y%m%d-%H%M%S)-$$}
case "${1:-systems}" in
  systems)
    exec nsys profile -t cuda,nvtx,osrt -o "$output" \
      python -m titantrain train -c configs/gpu.toml --set train.steps=6 --set "run.output=$output"
    ;;
  compute)
    exec ncu --set basic --kernel-name "regex:.*(norm|forward).*" --launch-count 8 \
      -o "$output" \
      python -m titantrain bench kernels --backend triton --ops rms_norm,tiled_attention --width 64 --rows 128
    ;;
  torch)
    python -m titantrain train -c "${CONFIG:-configs/debug.toml}" --set run.profile_steps=3 \
      --set "run.output=$output" --set train.steps=4
    exec python -m titantrain trace "$output/rank-0.trace.json" --out "$output/rank-0.profile.json"
    ;;
  *) echo "usage: profile.sh systems|compute|torch" >&2; exit 2 ;;
esac
