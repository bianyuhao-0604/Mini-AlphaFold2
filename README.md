# mini-af2 (MiniAlphaFold2)

A ~2M-parameter reimplementation of AlphaFold2 (Evoformer + IPA + recycling) that trains on a
single CUDA GPU, with starting configurations for an RTX 4090 48GB. Implements the core AF2 architecture
from the Nature 2021 Supplementary Information with a numerical-parity workflow against
[openfold](https://github.com/aqlaboratory/openfold) (PyTorch reference).

- Reproduction and configuration: `docs/REPRODUCE.md`.
- Status: Local CUDA smoke tests pass. Full-budget training on a 48 GB card has not been measured.

## Scope
- Coordinate output covers the backbone (N, CA, C, O). Distogram and pseudo-beta use CA.
  OpenFold Atom37 and chi tables are available for geometry work. Full sidechain reconstruction
  remains unimplemented.
- Distillation labels follow design doc v2.4: teacher pLDDT<50 residues masked from FAPE/L_aux/
  distogram/violation (per-residue; distogram per-pair), pLDDT supervision via L_conf candidate A
  (stop-gradient computed lDDT-Ca, x100 scale, 50-bin hard CE), exp_resolved truth-only.
- OpenFold comparisons cover shared operations described in the reproduction guide.
- The source distribution does not include training data, MSA databases or pretrained weights.

## Quickstart
```bash
pip install -e ".[dev,train,data]"
python -m pytest -m "not slow"
python scripts/infer.py --fasta tests/data/example.fasta --a3m tests/data/example.fasta --out runs/demo --cpu
```

The example runs with randomly initialized weights. Pass `--ckpt` for a trained checkpoint.
Prepare a training manifest using [the reproduction guide](docs/REPRODUCE.md) before running
`python scripts/train.py --config configs/train_stage0.yaml`.
Use a local A3M for inference while the ColabFold demo adapter is incompatible with the public API.

## Hardware
Budget and sentinel checks live in `tests/test_config_and_budgets.py` (pure Python, runs anywhere):
activation-memory estimator < 44GB on 48GB card, throughput sentinel `N_worker/t_p95 >= 6.7 samples/s`.

## License

Project code is covered by [MIT](LICENSE). The generated OpenFold tables carry
the upstream [Apache-2.0 license](LICENSE.openfold).
