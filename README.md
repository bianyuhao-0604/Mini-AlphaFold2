# mini-af2 (MiniAlphaFold2)

A ~2M-parameter reimplementation of AlphaFold2 (Evoformer + IPA + recycling) that trains on a
single CUDA GPU, with starting configurations for an RTX 4090 48GB. Implements the core AF2 architecture
from the Nature 2021 Supplementary Information with a numerical-parity workflow against
[openfold](https://github.com/aqlaboratory/openfold) (PyTorch reference).

- Reproduction and configuration: `docs/REPRODUCE.md`.
- Status: Local CUDA smoke tests pass. Full-budget training on a 48 GB card has not been measured.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/mini_af2/` | Installable Python package for model, features, losses, training, inference and evaluation |
| `scripts/` | Command-line entry points for training, inference and evaluation, plus maintenance scripts |
| `data/` | Dataset download, preprocessing and split scripts |
| `configs/` | Model, data, training-stage and evaluation settings |
| `tests/` | Regression tests and small test fixtures |
| `docs/` | Reproduction instructions |
| `.github/workflows/` | CI checks |

Run the commands below from the repository root. Dataset files and training outputs are created
under `data_cache/` and `runs/`.

## Scope
- Coordinate output covers the backbone (N, CA, C, O). Distogram and pseudo-beta use CA.
  OpenFold Atom37 and chi tables are available for geometry work. Full sidechain reconstruction
  remains unimplemented.
- Distillation labels follow design doc v2.4: teacher pLDDT<50 residues masked from FAPE/L_aux/
  distogram/violation (per-residue; distogram per-pair), pLDDT supervision via L_conf candidate A
  (stop-gradient computed lDDT-Ca, x100 scale, 50-bin hard CE), exp_resolved truth-only.
- OpenFold comparisons cover shared operations described in the reproduction guide.
- The source distribution does not include training data, MSA databases or pretrained weights.

## Clone and install

The commands below use PowerShell and Python 3.11. Run the remaining commands from the repository root.

```powershell
git clone https://github.com/bianyuhao-0604/Mini-AlphaFold2.git
Set-Location Mini-AlphaFold2
python -m venv .venv
$py = Join-Path (Get-Location) '.venv/Scripts/python.exe'
& $py -m pip install -e ".[dev,train,data]"
& $py -m pytest -m "not slow and not gpu" -q
```

## Run a small CPU training check

This example downloads two public RCSB structures, trains on one and validates on the other.
It uses the query sequence as the alignment, so it only needs access to GitHub, the Python package
index and RCSB. The small configuration and its outputs have separate paths from a full run.

```powershell
@'
from pathlib import Path
import yaml

base = Path("data_cache/quickstart")
base.mkdir(parents=True, exist_ok=True)
(base / "ids.txt").write_text("1CRN\n1UBQ\n", encoding="ascii")

data = yaml.safe_load(Path("configs/data.yaml").read_text(encoding="utf-8"))
data["data"]["base_dir"] = base.as_posix()
data["pipeline"].update(l1_dir=(base / "l1").as_posix(), workers=0,
                        crop_train=32, crop_eval=32, nclust=4, nextra=4)
data["dataloader"].update(batch_size=1, accum_steps=1)
(base / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")

train = yaml.safe_load(Path("configs/train_stage0.yaml").read_text(encoding="utf-8"))
train.update(max_samples=2, crop=32, recycle_train_range=[0], out_dir="runs/quickstart")
(base / "train.yaml").write_text(yaml.safe_dump(train), encoding="utf-8")
'@ | & $py -

& $py data/fetch_pdb.py --config data_cache/quickstart/data.yaml --ids data_cache/quickstart/ids.txt --strict
& $py data/preprocess_structures.py --config data_cache/quickstart/data.yaml --out-manifest data_cache/quickstart/l1/manifest.jsonl
& $py data/build_eval_sets.py --l1-manifest data_cache/quickstart/l1/manifest.jsonl --out-dir data_cache/quickstart/eval --val-limit 1 --external-limit 0
& $py scripts/train.py --config data_cache/quickstart/train.yaml --data-config data_cache/quickstart/data.yaml --device cpu
```

Look in `runs/quickstart/` for `latest.pt`, `training_metrics.jsonl`, `loss_curve.svg`,
`training_report.json`, and `eval_report.json`. This run checks the training and reporting pipeline.
Its validation score comes from one held-out structure.

## Train and evaluate on your dataset

Prepare your structures, optional A3Ms, and disjoint training and evaluation manifests using
the [reproduction guide](docs/REPRODUCE.md). For CUDA training, use a CUDA-enabled PyTorch build
and check that the environment can see the GPU.

```powershell
& $py -c "import torch; print(torch.cuda.is_available())"
& $py scripts/train.py --config configs/train_stage1.yaml --device cuda:0
& $py scripts/train.py --config configs/train_stage2.yaml --device cuda:0
& $py scripts/compare_models.py --manifest data_cache/eval/val_manifest.jsonl --checkpoint stage1=runs/stage1/latest.pt --checkpoint stage2=runs/stage2/latest.pt --device cuda:0
```

Stage 2 loads `runs/stage1/latest.pt`. The stage YAML `max_samples` sets the training budget.
The CLI `--max-samples` caps the number of input manifest rows.
Validation runs automatically when the default validation manifest exists. Use `--val-manifest`
to select a different holdout, and use the external holdout for final evaluation.

## Predict a structure

```powershell
& $py scripts/infer.py --fasta query.fasta --a3m query.a3m --ckpt runs/stage2/latest.pt --out runs/infer
```

The output includes `model.pdb` and `report.json`. Use a local A3M while the ColabFold demo
adapter is incompatible with the public API.

## Hardware
Budget and sentinel checks live in `tests/test_config_and_budgets.py` (pure Python, runs anywhere):
activation-memory estimator < 44GB on 48GB card, throughput sentinel `N_worker/t_p95 >= 6.7 samples/s`.

## License

Project code is covered by [MIT](LICENSE). The generated OpenFold tables carry
the upstream [Apache-2.0 license](LICENSE.openfold).
