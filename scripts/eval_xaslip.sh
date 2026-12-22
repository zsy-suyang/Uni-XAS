#!/usr/bin/env bash
set -euo pipefail

# Evaluate Stage 1 XASLip bidirectional cross-modal retrieval
CONFIG="${1:-config/xaslip.yml}"
CHECKPOINT="${2:-weights/xaslip/best_score.pth}"
OUTPUT_DIR="${3:-outputs/eval_xaslip}"

python testing/xaslip_test.py \
    --config "${CONFIG}" \
    --checkpoint "${CHECKPOINT}" \
    --output-dir "${OUTPUT_DIR}" \
    --retrieval-modes global,within_absorber,within_absorber_same_node \
    --seed 42
