#!/usr/bin/env bash
set -euo pipefail

# Stage 1: Train XASLip cross-modal alignment model
# Usage:
#   bash scripts/train_xaslip.sh          # single GPU
#   NPROC=4 bash scripts/train_xaslip.sh  # multi-GPU DDP

NPROC="${NPROC:-1}"
CONFIG="${1:-config/xaslip.yml}"

if [ "${NPROC}" -gt 1 ]; then
    torchrun --nproc_per_node="${NPROC}" main.py --config "${CONFIG}"
else
    python main.py --config "${CONFIG}"
fi
