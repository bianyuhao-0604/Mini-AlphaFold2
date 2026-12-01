#!/usr/bin/env bash
# Stage-0 smoke: 2k samples + single-batch overfit (design S6/S11).
set -euo pipefail
python scripts/train.py --config configs/train_stage0.yaml --max-samples "${1:-2000}"
python scripts/train.py --config configs/train_stage0.yaml --max-samples 100 --manifest data_cache/overfit.jsonl
