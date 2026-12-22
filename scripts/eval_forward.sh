#!/usr/bin/env bash
set -euo pipefail

# Evaluate Stage 2 Forward anchored absolute-spectrum prediction
CONFIG="${1:-config/forward.yml}"
CHECKPOINT="${2:-weights/forward/best_score.pth}"
OUTPUT_DIR="${3:-outputs/eval_forward}"

python testing/forward_test.py \
    --config "${CONFIG}" \
    --checkpoint "${CHECKPOINT}" \
    --energy-csv datasets/Energy_Ele_Norm.csv \
    --output-dir "${OUTPUT_DIR}" \
    --split valid \
    --batch-size 256 \
    --bank-batch-size 256 \
    --num-workers 8 \
    --seed 42 \
    --no-vis
