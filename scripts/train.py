"""CLI trainer: python scripts/train.py --config configs/train_stage1.yaml [--max-samples N]."""
import argparse
import json
import sys
from copy import deepcopy
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch.utils.data import DataLoader

from mini_af2.config import load_model_cfg, load_yaml
from mini_af2.features.dataset import MiniAf2Dataset, collate
from mini_af2.loss.total import total_loss_b
from mini_af2.model.mini_af2 import MiniAF2
from mini_af2.train.loop import Trainer
from mini_af2.train.reporting import TrainingReporter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model-config", default="configs/model_mini.yaml")
    ap.add_argument("--data-config", default="configs/data.yaml")
    ap.add_argument("--manifest", type=Path, help="override the automatic training manifest selection")
    ap.add_argument("--val-manifest", type=Path, help="holdout JSONL for final validation")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--batch-size", type=int, help="override the physical batch size")
    ap.add_argument("--init-from", default=None,
                    help="checkpoint to warm-start from; overrides config init_from")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    import random
    tcfg = load_yaml(a.config); dcfg = load_yaml(a.data_config)
    if a.val_manifest is not None and not a.val_manifest.is_file():
        ap.error(f"validation manifest not found: {a.val_manifest}")
    val_manifest = a.val_manifest or (
        Path(dcfg["data"].get("base_dir", "data_cache")) / "eval/val_manifest.jsonl"
    )
    eval_data_cfg = deepcopy(dcfg)
    max_samples = tcfg["max_samples"]
    checkpoint_interval = tcfg.get("ckpt_every_samples", 100000)
    if max_samples < 1 or checkpoint_interval < 1:
        ap.error("training sample budget and checkpoint interval must be positive")
    leakage_filter = None
    if a.manifest is None:
        l1_dir = Path(dcfg["pipeline"]["l1_dir"])
        filtered = l1_dir / "manifest_filtered.jsonl"
        split = l1_dir / "manifest_train.jsonl"
        if split.is_file():
            a.manifest = split
            leakage_filter = filtered if filtered.is_file() else None
        else:
            a.manifest = filtered if filtered.is_file() else l1_dir / "manifest.jsonl"
    workers = int(tcfg.get("workers", dcfg["pipeline"]["workers"]))
    random.seed(tcfg["seed"]); torch.manual_seed(tcfg["seed"])
    cfg = load_model_cfg(a.model_config)
    batch_size = a.batch_size if a.batch_size is not None else tcfg.get(
        "batch_size", dcfg["dataloader"]["batch_size"]
    )
    if batch_size < 1:
        ap.error("batch size must be positive")
    dcfg["dataloader"]["batch_size"] = batch_size
    if "crop" in tcfg:
        dcfg["pipeline"]["crop_train"] = tcfg["crop"]
    if "nclust" in tcfg:
        dcfg["pipeline"]["nclust"] = tcfg["nclust"]; dcfg["pipeline"]["nextra"] = tcfg["nextra"]
    recycle_range = tcfg.get("recycle_train_range", cfg.recycle_train)
    if not recycle_range or any(not isinstance(value, int) or value < 0 for value in recycle_range):
        ap.error("recycle_train_range must contain nonnegative integers")
    accum_steps = dcfg["dataloader"].get("accum_steps", 1)
    if not isinstance(accum_steps, int) or accum_steps < 1:
        ap.error("accum_steps must be a positive integer")
    loss_cfg = dict(load_yaml(a.model_config)["loss"])
    bert_mask_rate = float(loss_cfg["bert_mask_rate"])
    if not 0 <= bert_mask_rate <= 1:
        ap.error("bert_mask_rate must be between zero and one")
    ds = MiniAf2Dataset(a.manifest, cfg, dcfg, recycle_variants=max(recycle_range) + 1,
                        bert_mask_rate=bert_mask_rate)
    if leakage_filter is not None:
        with leakage_filter.open() as handle:
            eligible = {json.loads(line)["sample_id"] for line in handle if line.strip()}
        ds.rows = [row for row in ds.rows if row["sample_id"] in eligible]
    if a.max_samples is not None:
        if a.max_samples < 1:
            ap.error("--max-samples must be positive")
        ds.rows = ds.rows[: a.max_samples]
    if not len(ds):
        ap.error(f"training manifest contains no samples: {a.manifest}")
    dl = DataLoader(ds, batch_size=batch_size, collate_fn=collate,
                    num_workers=workers, shuffle=True, drop_last=len(ds) >= batch_size,
                    prefetch_factor=(dcfg["dataloader"]["prefetch_factor"] if workers > 0 else None),
                    pin_memory=dcfg["dataloader"].get("pin_memory", False)
                    and torch.device(a.device).type == "cuda",
                    persistent_workers=(workers > 0))
    loss_cfg["violation_ramp"] = tcfg.get("violation_ramp", True)
    loss_cfg["violation_ramp_start_frac"] = tcfg.get("violation_ramp_start_frac", 0.6)
    loss_cfg["mask_threshold"] = tcfg.get("mask_threshold", 50.0)
    model = MiniAF2(cfg)
    init_from = a.init_from or tcfg.get("init_from")
    print(f"[train] stage={tcfg.get('stage')} lr={tcfg['lr']} "
          f"max_samples={tcfg['max_samples']} batch_size={batch_size} "
          f"crop={dcfg['pipeline']['crop_train']} device={a.device} "
          f"manifest={a.manifest} out_dir={tcfg['out_dir']}")
    if init_from:
        _load_init_weights(model, init_from)
    trainer = Trainer(model, cfg, tcfg, dcfg, device=a.device)
    out = Path(tcfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    reporter = TrainingReporter(out)
    while trainer.samples_seen < max_samples:
        samples_before_epoch = trainer.samples_seen
        batches = iter(dl)
        while trainer.samples_seen < max_samples:
            remaining = max_samples - trainer.samples_seen
            group_size = min(accum_steps, (remaining + batch_size - 1) // batch_size)
            group = list(islice(batches, group_size))
            if not group:
                break
            samples_before_batch = trainer.samples_seen
            res = trainer.train_batches(group, lambda o, b, f: _loss_pair(o, b, loss_cfg, f))
            if res is None:
                continue
            reporter.record(trainer.step, trainer.samples_seen, res)
            finished = trainer.samples_seen >= max_samples
            crossed_interval = (
                samples_before_batch // checkpoint_interval
                < trainer.samples_seen // checkpoint_interval
            )
            if finished or crossed_interval:
                torch.save({"model": model.state_dict(), "step": trainer.step}, out / "latest.pt")
            if finished:
                break
        if trainer.samples_seen == samples_before_epoch:
            raise SystemExit("[train] no samples completed in a full pass over the training data")
    reporter.finish(trainer, cfg, eval_data_cfg, val_manifest, ds.rows)


def _load_init_weights(model, path):
    """Warm-start from a checkpoint: the documented stage-N -> stage-N+1 fine-tune.

    Optimiser state and step counter are intentionally NOT restored: each stage
    restarts its own LR schedule over a fresh sample budget.
    """
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"[train] init_from checkpoint not found: {p}")
    ckpt = torch.load(p, map_location="cpu", weights_only=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:  # model-config mismatch must fail loudly
        raise SystemExit(f"[train] init_from {p} does not match {type(model).__name__}: {exc}") from exc
    step = ckpt.get("step") if isinstance(ckpt, dict) else None
    print(f"[train] warm-start from {p} (ckpt step={step}, {sum(t.numel() for t in state.values())} "
          f"scalars, {len(state)} tensors)")


def _loss_pair(outputs, batch, loss_cfg, step_frac):
    """Trainer expects (loss|None, terms) but tolerates a None loss on its own."""
    l = _loss(outputs, batch, loss_cfg, step_frac)
    return (None, None) if l is None else (l, {})


def _loss(outputs, batch, loss_cfg, step_frac):
    tot = 0.0; n = 0
    for b in range(batch["res_mask"].shape[0]):
        l, _ = total_loss_b(outputs, batch, b, None, loss_cfg, step_frac)
        if l is None:
            return None
        tot = tot + l; n += 1
    return tot / max(1, n)


if __name__ == "__main__":
    main()
