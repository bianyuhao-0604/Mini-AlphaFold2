"""Evaluation driver (design §8): mutual-exclusive buckets, calibration, leakage audit,
frozen-vs-strict MSA split reporting.

Library use: ``run_eval(manifest, model, cfg, data_cfg, device)``.
CLI use: ``python -m mini_af2.eval.run_eval --manifest ... [--ckpt ...]``
(or ``python scripts/eval.py ...``, same options).
"""
import argparse
import json
import pickle
from pathlib import Path

import torch

from ..config import load_model_cfg, load_yaml
from ..features.dataset import load_sample
from ..features.feature_pipeline import build_batch
from ..infer.pipeline import plddt_to_0_100, predict
from .lddt import lddt_ca_per_residue
from .leakage_metrics import build_hash_index, overlap_rate


def bucket_of(depth, n_domains):
    if depth > 200:
        return "deep_single" if n_domains == 1 else "deep_multi"
    return "shallow_single" if n_domains == 1 else "shallow_multi"


@torch.no_grad()
def run_eval(manifest_path, model, cfg, data_cfg, device, index=None,
             out="runs/eval_report.json", recycle_iters=2):
    rows = [json.loads(line) for line in Path(manifest_path).read_text().splitlines() if line.strip()]
    per_bucket, calib = {}, [[] for _ in range(10)]
    for row in rows:
        sample = row["sample"] if "sample" in row else load_sample(row, data_cfg)
        batch = build_batch(sample, cfg, data_cfg, list(range(recycle_iters + 1)), train=False)
        # pack the single sample into a batch of one before the model sees it
        batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) and v.dim() >= 1 else v)
                 for k, v in batch.items()}
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        pred = predict(model, cfg, batch, device, recycle_iters=recycle_iters)
        n_res = int(batch["n_res"][0]) if torch.is_tensor(batch["n_res"]) else int(batch["n_res"])
        pred_ca = pred["rigid_final"][1][0, :n_res].float()
        true_ca = batch["coords_bb"][0, :n_res, 1].to(device)
        mask = batch["res_mask"][0, :n_res] * batch["bb_mask"][0, :n_res, 1]
        lddt, valid = lddt_ca_per_residue(pred_ca, true_ca, mask)
        plddt = plddt_to_0_100(pred["plddt"][0, :n_res])
        key = bucket_of(row.get("msa_depth", len(sample["msa_seqs"])), row.get("n_domains", 1))
        valid = valid.bool()
        if valid.any():
            per_bucket.setdefault(key, []).append(float(lddt[valid].mean()))
        for i in valid.nonzero().flatten().tolist():
            b = min(9, int(plddt[i] // 10))
            calib[b].append(float(abs(plddt[i] / 100.0 - float(lddt[i]))))
    report = {"buckets": {k: sum(v) / len(v) for k, v in per_bucket.items() if v},
              "n_per_bucket": {k: len(v) for k, v in per_bucket.items()},
              "calibration_abs_dev": [sum(v) / len(v) if v else None for v in calib],
              "msa_overlap_audit": None if index is None else {
                  r["sample_id"]: overlap_rate(r["msa_path"], index)
                  for r in rows[:100] if r.get("msa_path")}}
    if out is not None:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def _load_model_for_eval(ckpt, model_config, device):
    from ..model.mini_af2 import MiniAF2

    cfg = load_model_cfg(model_config)
    model = MiniAF2(cfg)
    if ckpt:
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("model", state))
    return model.to(device).eval(), cfg


def _load_index(spec):
    """`--index` accepts a pickled hash set or an a3m/glob used to build one."""
    path = Path(spec)
    if path.suffix == ".pkl":
        with path.open("rb") as fh:
            return pickle.load(fh)
    candidates = sorted(path.parent.glob(path.name)) if any(c in spec for c in "*?[") else [path]
    if not candidates:
        raise SystemExit(f"[eval] no MSA files matched --index {spec}")
    return build_hash_index(candidates)


def main(argv=None):
    ap = argparse.ArgumentParser(description="mini-af2 evaluation driver (design §8)")
    ap.add_argument("--manifest", required=True, help="eval manifest.jsonl")
    ap.add_argument("--model-config", default="configs/model_mini.yaml")
    ap.add_argument("--data-config", default="configs/data.yaml")
    ap.add_argument("--ckpt", default=None, help="checkpoint; omit for random weights")
    ap.add_argument("--out", default="runs/eval_report.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--recycle-iters", type=int, default=2)
    ap.add_argument("--index", default=None, help="hash_index.pkl or a3m/glob for the leakage audit")
    a = ap.parse_args(argv)
    if a.recycle_iters < 0:
        ap.error("--recycle-iters must be nonnegative")
    model, cfg = _load_model_for_eval(a.ckpt, a.model_config, a.device)
    report = run_eval(a.manifest, model, cfg, load_yaml(a.data_config), a.device,
                      index=_load_index(a.index) if a.index else None,
                      out=a.out, recycle_iters=a.recycle_iters)
    print(json.dumps(report["buckets"], indent=2))
    print(f"[eval] report -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
