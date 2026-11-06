#!/bin/bash
# 01_prepare_data.sh: fetch and verify the evaluation datasets (CPU, a few minutes; run once from the repository root).
# Writes ./math_consolidated_test (MATH test, 5,000) and warms the Hugging Face cache for GPQA main (448, gated: needs
# HF_TOKEN with accepted terms) and LSAT-AR (1,585). Exits non-zero if any content hash differs from the paper copy.
#
# Usage: bash launch/01_prepare_data.sh [math,gpqa,lsat]
source "$(dirname "$0")/common.sh"
python -u src/scripts/prepare_datasets.py --datasets "${1:-math,gpqa,lsat}" --out_dir .
