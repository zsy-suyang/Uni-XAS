#!/usr/bin/env bash
set -euo pipefail

# Stage 2 (Forward): Train anchored absolute-spectrum predictor (RAG + Latent Consistency)
# Usage:
#   bash scripts/train_forward.sh          # single GPU
#   NPROC=4 bash scripts/train_forward.sh  # multi-GPU DDP

NPROC="${NPROC:-1}"
CONFIG="${1:-config/forward.yml}"

if [ "${NPROC}" -gt 1 ]; then
    torchrun --nproc_per_node="${NPROC}" main.py --config "${CONFIG}"
else
    python main.py --config "${CONFIG}"
fi
