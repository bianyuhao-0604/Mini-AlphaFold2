"""CLI: python scripts/eval.py --manifest runs/eval/val_manifest.jsonl [--ckpt ...].

Thin wrapper so evaluation is reachable from ``scripts/`` like train/infer; the
implementation lives in ``mini_af2.eval.run_eval``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_af2.eval.run_eval import main

if __name__ == "__main__":
    raise SystemExit(main())
