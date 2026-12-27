#!/usr/bin/env bash
set -euo pipefail
mkdir -p runs/profiles
case "${1:-systems}" in
  systems)
    exec nsys profile -t cuda,nvtx,osrt -o runs/profiles/training --force-overwrite=true \
      python -m titantrain train -c configs/gpu.toml --set train.steps=6 --set run.output=runs/profile
    ;;
  compute)
    exec ncu --set basic --kernel-name "regex:.*(norm|forward).*" --launch-count 8 \
      -o runs/profiles/kernels --force-overwrite \
      python -m titantrain bench kernels --backend triton --ops rms_norm,tiled_attention --width 64 --rows 128
    ;;
  torch)
    exec python -m titantrain train -c configs/debug.toml --set run.profile_steps=3 \
      --set run.output=runs/profile --set train.steps=4
    ;;
  *) echo "usage: profile.sh systems|compute|torch" >&2; exit 2 ;;
esac
