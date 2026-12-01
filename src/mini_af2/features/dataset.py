"""Dataset wrapper: L0/L1 samples -> feature batches with per-recycle variant seeds (design §3/§10)."""
import gzip
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from ..constants import RESTYPES
from ..train.seed import derive_seed


class MiniAf2Dataset(Dataset):
    """Sample source: L1 manifest jsonl with fields
    {sample_id, msa_path, struct_path, is_truth, teacher_plddt_path|null}."""

    def __init__(self, manifest_path, model_cfg, data_cfg, recycle_variants=3, train=True, base_seed=0,
                 bert_mask_rate=0.15):
        self.rows = [json.loads(l) for l in Path(manifest_path).read_text().splitlines() if l.strip()]
        self.model_cfg, self.data_cfg = model_cfg, data_cfg
        self.recycle_variants, self.train, self.base_seed = recycle_variants, train, base_seed
        self.bert_mask_rate = bert_mask_rate
        self.mix_distill_prob = data_cfg["data"]["distill_mix_prob"]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        from .feature_pipeline import build_batch
        row = self.rows[idx]
        sample = load_sample(row, self.data_cfg)
        seeds = [derive_seed(self.base_seed, row["sample_id"], r) for r in range(self.recycle_variants)]
        return build_batch(sample, self.model_cfg, self.data_cfg, seeds, train=self.train,
                           bert_mask_rate=self.bert_mask_rate)


def load_sample(row, data_cfg):
    """Materialize a sample dict from L0/L1 artifacts (json/npz).  numpy required only here."""
    import numpy as np
    with np.load(row["struct_path"]) as st:
        n_res = int(st["n_res"])
        aatype = st["aatype"][:n_res].tolist()
        coords = st["coords_bb"][:n_res]
        mask = st["mask_bb"][:n_res]
    from .a3m import dedup, deletion_lengths, parse_a3m, strip_inserts
    if row.get("msa_path"):
        msa_path = Path(row["msa_path"])
        opener = gzip.open if msa_path.suffix == ".gz" else open
        with opener(msa_path, "rt") as msa_file:
            recs = dedup(parse_a3m(msa_file.read()))[: data_cfg["pipeline"]["max_msa_rows"]]
        seqs = [strip_inserts(s) for _, s in recs]
        dels = [deletion_lengths(s) for _, s in recs]
    else:
        seqs = ["".join(RESTYPES[i] for i in aatype)]
        dels = [[0] * n_res]
    return {
        "sample_id": row["sample_id"],
        "msa_seqs": seqs,
        "del_means": dels,
        "aatype": aatype,
        "coords_bb": coords,
        "mask_bb": mask,
        "is_truth": bool(row.get("is_truth", False)),
        "teacher_plddt": (np.load(row["teacher_plddt_path"])["plddt"].tolist()
                          if row.get("teacher_plddt_path") else None),
    }


def collate(samples):
    """Stack fixed-crop tensors to (B,...); keep lists for strings/ints used per-sample."""
    out = {}
    for k in samples[0]:
        vals = [s[k] for s in samples]
        if torch.is_tensor(vals[0]):
            out[k] = torch.stack(vals, 0)
        elif isinstance(vals[0], (int, float, bool)):
            out[k] = torch.tensor(vals)
        else:
            out[k] = vals
    return out
