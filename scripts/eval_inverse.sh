#!/usr/bin/env bash
set -euo pipefail

# Evaluate Stage 2 Inverse PR-Flow local-structure generation
CONFIG="${1:-config/inverse.yml}"
CHECKPOINT="${2:-weights/inverse/best_score.pth}"
OUTPUT_DIR="${3:-outputs/eval_inverse}"

python testing/inverse_test.py \
    --config "${CONFIG}" \
    --checkpoint "${CHECKPOINT}" \
    --energy-csv datasets/Energy_Ele_Norm.csv \
    --output-dir "${OUTPUT_DIR}" \
    --split valid \
    --batch-size 64 \
    --bank-batch-size 256 \
    --num-workers 8 \
    --sample-steps 150 \
    --num-hypotheses 5 \
    --seed 42
