#!/usr/bin/env bash
set -euo pipefail
# Single-host defaults. For multiple hosts all agents need the same ID and rendezvous endpoint.
config=${1:-configs/gloo.toml}
if (( $# )); then shift; fi
exec bash "$(dirname "$0")/torchrun.sh" --module titantrain train --config "$config" --resume "$@"
