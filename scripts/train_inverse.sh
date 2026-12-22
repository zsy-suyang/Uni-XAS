#!/usr/bin/env bash
set -euo pipefail

# Stage 2 (Inverse): Train PR-Flow local-structure generator
# Usage:
#   bash scripts/train_inverse.sh          # single GPU
#   NPROC=4 bash scripts/train_inverse.sh  # multi-GPU DDP

NPROC="${NPROC:-1}"
CONFIG="${1:-config/inverse.yml}"

if [ "${NPROC}" -gt 1 ]; then
    torchrun --nproc_per_node="${NPROC}" main.py --config "${CONFIG}"
else
    python main.py --config "${CONFIG}"
fi
