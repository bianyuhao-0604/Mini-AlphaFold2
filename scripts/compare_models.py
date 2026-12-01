"""Compare mini-af2 checkpoints and a seeded random baseline on one holdout manifest."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from mini_af2.config import load_yaml
from mini_af2.eval.run_eval import _load_model_for_eval, run_eval


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="held-out evaluation JSONL")
    parser.add_argument("--checkpoint", action="append", required=True, metavar="NAME=PATH",
                        help="checkpoint to evaluate, repeat for each model")
    parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_mini.yaml"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--recycle-iters", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0, help="random baseline initialization seed")
    parser.add_argument("--out", type=Path, default=Path("runs/model_comparison.json"))
    args = parser.parse_args(argv)
    if args.recycle_iters < 0:
        parser.error("--recycle-iters must be nonnegative")
    if not 0 <= args.seed < 2**64:
        parser.error("--seed must be between 0 and 2**64 - 1")
    checkpoints = {"random": None}
    for spec in args.checkpoint:
        name, separator, path = spec.partition("=")
        name, path = name.strip(), path.strip()
        if not separator or not name or not path or name in checkpoints:
            parser.error("--checkpoint requires a unique NAME=PATH (the name random is reserved)")
        checkpoints[name] = Path(path)
    inputs = [args.manifest, args.model_config, args.data_config]
    inputs.extend(path for path in checkpoints.values() if path is not None)
    for path in inputs:
        if not path.is_file():
            parser.error(f"input file not found: {path}")
        if path.resolve() == args.out.resolve():
            parser.error("--out must be separate from input files")

    data_cfg = load_yaml(args.data_config)
    torch.manual_seed(args.seed)
    report = {
        "manifest": str(args.manifest),
        "model_config": str(args.model_config),
        "data_config": str(args.data_config),
        "device": args.device,
        "recycle_iters": args.recycle_iters,
        "baseline_seed": args.seed,
        "models": {},
    }
    for name, checkpoint in checkpoints.items():
        print(f"[compare] evaluating {name}", flush=True)
        model, cfg = _load_model_for_eval(checkpoint, args.model_config, args.device)
        metrics = run_eval(args.manifest, model, cfg, data_cfg, args.device, out=None,
                           recycle_iters=args.recycle_iters)
        del model
        counts = metrics["n_per_bucket"]
        sample_count = sum(counts.values())
        if not sample_count:
            parser.error("no scoreable chains with valid C-alpha neighbors in the manifest")
        overall = sum(metrics["buckets"][key] * count for key, count in counts.items()) / sample_count
        if name == "random":
            baseline = overall
        result = {
            "checkpoint": str(checkpoint) if checkpoint is not None else None,
            "overall_lddt_ca": overall,
            "delta_vs_random": overall - baseline,
            "scored_chains": sample_count,
            **metrics,
        }
        report["models"][name] = result
        print(f"[compare] {name}: lDDT-Ca {overall:.4f}, delta {result['delta_vs_random']:+.4f}, "
              f"{sample_count} chains", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[compare] report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
