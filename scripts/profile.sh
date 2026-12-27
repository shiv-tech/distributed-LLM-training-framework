#!/usr/bin/env bash
set -euo pipefail
mkdir -p runs/profiles
output=${RUN_DIR:-runs/profiles/${1:-systems}-$(date -u +%Y%m%d-%H%M%S)-$$}
case "${1:-systems}" in
  operators)
    shift
    mkdir -p "$output"
    nsys profile --sample=none --cpuctxsw=none -t cuda,nvtx \
      --capture-range=cudaProfilerApi --capture-range-end=stop \
      --output "$output/operators" python scripts/profile_operators.py "$output" "$@"
    nsys stats --report nvtx_sum,nvtx_kern_sum --format csv \
      --output "$output/summary" "$output/operators.nsys-rep"
    exec python scripts/trace_operators.py "$output"
    ;;
  native)
    binary=${CUDA_TESTS:-build/cuda_tests}
    if [[ ! -x "$binary" ]]; then
      echo "Build cuda_tests with TITANTRAIN_CUDA=ON and BUILD_TESTING=ON first" >&2
      exit 2
    fi
    mkdir -p "$output"
    nsys profile --sample=none --cpuctxsw=none -t cuda,nvtx --cuda-memory-usage=true \
      --output "$output/native" "$binary" --gtest_color=no
    exec nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum \
      --format csv --output "$output/summary" "$output/native.nsys-rep"
    ;;
  systems)
    exec nsys profile -t cuda,nvtx,osrt -o "$output" \
      python -m titantrain train -c configs/gpu.toml --set train.steps=6 --set "run.output=$output"
    ;;
  compute)
    exec ncu --clock-control none --set basic --kernel-name "regex:.*(norm|forward).*" --launch-count 8 \
      -o "$output" \
      python -m titantrain bench kernels --backend triton --ops rms_norm,tiled_attention --width 64 --rows 128
    ;;
  torch)
    python -m titantrain train -c "${CONFIG:-configs/debug.toml}" --set run.profile_steps=3 \
      --set "run.output=$output" --set train.steps=4
    exec python -m titantrain trace "$output/rank-0.trace.json" --out "$output/rank-0.profile.json"
    ;;
  *) echo "usage: profile.sh systems|compute|torch|native|operators" >&2; exit 2 ;;
esac
