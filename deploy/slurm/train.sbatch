#!/usr/bin/env bash
#SBATCH --job-name=titantrain
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --output=%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export NNODES="$SLURM_NNODES"
export NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
export RDZV_ID="$SLURM_JOB_ID"
mapfile -t hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export RDZV_ENDPOINT="${hosts[0]}:$((20000+SLURM_JOB_ID%20000))"
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK/NPROC_PER_NODE))
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
out="${TITANTRAIN_OUTPUT:-$SLURM_SUBMIT_DIR/runs/slurm-$SLURM_JOB_ID}"
mkdir -p "$out"
# A previous cooperative stop must not immediately interrupt a requeued allocation.
rm -f -- "$out/.stop"
trap 'touch "$out/.stop"' USR1
srun --kill-on-bad-exit=1 bash scripts/launch.sh "${1:-configs/hybrid.toml}" --set "run.output=$out" &
launcher=$!
while true; do
    result=0
    wait "$launcher" || result=$?
    if ! kill -0 "$launcher" 2>/dev/null; then exit "$result"; fi
done
