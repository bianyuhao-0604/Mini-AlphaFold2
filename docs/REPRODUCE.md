# Reproduce mini-af2

1. **M0 (this repo)** — code + fast tests: `pytest -m "not slow and not gpu"`.
2. **M1 data** — run `python data/download_ops_subset.py --config configs/data.yaml --dry-run`,
   then fetch PDB (`data/fetch_pdb.py`), preprocess to L1 (`data/preprocess_structures.py`),
   build the global canonical sequence library + provenance + hash index
   (`data/build_global_seq_lib.py`), run leakage tooling (`data/leakage_check.py`),
   build disjoint training and evaluation manifests (`data/build_eval_sets.py`).
   Install the data dependencies with `pip install -e ".[data]"` before preprocessing.
   L1 preprocessing uses the initial PDB release date and skips entries without a known release
   date. Use `--date-cutoff YYYY-MM-DD` to override `data.pdb.train_date_cutoff`.
   For L1 rows without an MSA, the training loader uses the structure's query sequence alone.
   Set `msa_path` to an A3M or gzipped A3M file to use an alignment.
   Give the leakage audit a target list with a PDB ID and protein sequence on each line.
   After building the sequence library, run `python data/leakage_check.py` to write
   `data_cache/l1/manifest_filtered.jsonl`. Run `python data/build_eval_sets.py` to create
   `manifest_train.jsonl` and the two holdout manifests. Default training uses the training split
   and intersects it with the leakage-filtered IDs when both files exist. For small inputs,
   use `--val-limit` and `--external-limit` to leave enough samples in the training split.
   Pass a custom training split explicitly with `scripts/train.py --manifest`.
3. **M2 parity checks** — With OpenFold's source on `PYTHONPATH`, install PyTorch, NumPy and
   `dm-tree`, then run `python -m pytest -m slow`. The tests cover Atom37 and chi tables,
   MSA residue one-hot features after channel remapping, backbone frames and masked FAPE
   using OpenFold rigid transformations. To regenerate the runtime tables from an OpenFold
   checkout, run `python scripts/sync_constants_from_openfold.py --openfold-repo <path>`.
   Mini-af2 keeps its existing residue and MSA index order for data and checkpoint compatibility.
4. **M3/M4** — Install a CUDA-enabled PyTorch build, then run
   `python scripts/train.py --config configs/train_stage1.yaml --device cuda:0`.
   Run Stage 2 with `configs/train_stage2.yaml` after Stage 1 writes `latest.pt`.
   Both stages use BF16 autocast and Evoformer activation checkpointing. The starting
   physical batch sizes are 2 at 256 residues and 1 at 384 residues. Use `--batch-size`
   to tune the physical batch after measuring peak VRAM on the target card.
   `dataloader.accum_steps` sets the number of physical batches per optimizer update.
   The final update of an epoch or sample budget can use fewer batches.
   At completion the stage output directory contains `latest.pt`, `training_metrics.jsonl`,
   `loss_curve.svg` and `training_report.json`. The latter records the final validation status.
   If `<data.base_dir>/eval/val_manifest.jsonl` exists, the final weights are evaluated there and
   the scores are written to `eval_report.json`. Use `--val-manifest` for a different holdout.
   Validation samples whose IDs overlap training cause validation to be skipped.
5. **CUDA inference** — `python scripts/infer.py --fasta query.fasta --a3m query.a3m
   --ckpt runs/stage2/latest.pt --out runs/infer`. A local A3M bypasses external MSA search.
   Sequences longer than `pipeline.crop_eval` produce a centered fragment with original
   residue numbering. The JSON report records the fragment's query bounds.
6. **Checkpoint evaluation** — Use validation to compare checkpoints, then use the external
   holdout to report the selected model. Run this from the repository root.

   ```bash
   python scripts/compare_models.py --manifest data_cache/eval/val_manifest.jsonl --checkpoint stage1=runs/stage1/latest.pt --checkpoint stage2=runs/stage2/latest.pt --out runs/model_comparison.json
   ```

   The JSON includes a seeded random baseline, chain-weighted overall Cα lDDT on a 0–1 scale,
   each checkpoint's absolute difference from that baseline, per-bucket scores and sample counts,
   and per-confidence-bin pLDDT absolute errors. Higher lDDT and lower confidence error are better.
   The comparison shares one data configuration, including MSA paths and evaluation crop size.

Full feature pipeline, triangle attention, IPA and Evoformer comparisons remain M2 milestones,
along with the candidate decisions for confidence supervision and training recycle range.
