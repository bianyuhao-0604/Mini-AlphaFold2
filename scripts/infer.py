"""CLI inference: python scripts/infer.py --fasta seq.fasta --out runs/demo [--mode aligned|demo|strict]."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_af2.config import load_model_cfg, load_yaml
from mini_af2.constants import RESIDX
from mini_af2.features.a3m import dedup, deletion_lengths, parse_a3m, strip_inserts
from mini_af2.features.feature_pipeline import build_batch, crop_slice
from mini_af2.infer import msa_client
from mini_af2.infer.pipeline import backbone_coords, load_model, plddt_to_0_100, predict
from mini_af2.infer.report import fingerprint, low_confidence_segments, write_pdb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--a3m", type=Path, help="use a local alignment for the FASTA query")
    ap.add_argument("--out", default="runs/infer")
    ap.add_argument("--mode", default="aligned", choices=["aligned", "demo", "strict"])
    ap.add_argument("--demo", action="store_true", help="force demo mode")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    device = "cpu" if a.cpu else ("cuda" if __import__("torch").cuda.is_available() else "cpu")
    if a.demo:
        a.mode = "demo"
    cfg = load_model_cfg(); dcfg = load_yaml("configs/data.yaml")
    model, _ = load_model(a.ckpt, device)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.a3m:
        a3m, ver = a.a3m.read_text(), "local-a3m"
    elif a.mode == "demo":
        a3m, ver = msa_client.demo_colabfold(a.fasta, out)
    elif a.mode == "aligned":
        a3m, ver = msa_client.aligned_mmseqs2(a.fasta, {"target_db": "data_cache/seq_lib/seqs.fasta"}, out)
    else:
        a3m, ver = msa_client.strict_jackhmmer(a.fasta, {"dbs": [("uniref90", "jackhmmer", "dbs/uniref90")]}, out)
    mode = "local" if a.a3m else a.mode
    query = msa_client.read_query_fasta(a.fasta)
    recs = dedup(parse_a3m(a3m))
    seqs = [strip_inserts(s) for _, s in recs]
    if not seqs or seqs[0] != query or any(len(seq) != len(query) for seq in seqs):
        ap.error("A3M must start with the FASTA query and align every row to its length")
    L = len(query)
    sample = {"sample_id": Path(a.fasta).stem, "msa_seqs": seqs,
              "del_means": [deletion_lengths(s) for _, s in recs],
              "aatype": [RESIDX.get(aa, RESIDX["X"]) for aa in query],
              "coords_bb": [[[0.0, 0.0, 0.0]] * 4] * L,
              "mask_bb": [[0.0] * 4] * L, "is_truth": False, "teacher_plddt": None}
    # do not evaluate padding for short inputs: crop to the query length (max 384)
    dcfg["pipeline"]["crop_eval"] = max(4, min(int(dcfg["pipeline"]["crop_eval"]), L))
    batch = build_batch(sample, cfg, dcfg, [0, 1, 2], train=False)
    batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
    res = predict(model, cfg, batch, device)
    start, end = crop_slice(L, dcfg["pipeline"]["crop_eval"], train=False)
    n_res = end - start
    plddt = plddt_to_0_100(res["plddt"][0, :n_res]).tolist()
    coords = backbone_coords(res)[:n_res].float().cpu().numpy()
    write_pdb(out / "model.pdb", coords, plddt, query[start:end], residue_start=start + 1)
    segs = low_confidence_segments(plddt)
    (out / "report.json").write_text(json.dumps({
        "fingerprint": fingerprint("mini-af2-0.1.0", ver, mode),
        "plddt": plddt, "low_confidence_segments": segs, "query_start": start + 1, "query_end": end,
        "demo_note": msa_client.DEMO_NOTE if mode == "demo" else None}, indent=2) + "\n")
    print(f"done: {out}/model.pdb | mean pLDDT {sum(plddt)/len(plddt):.1f} | low-conf segs {segs}")


if __name__ == "__main__":
    main()
