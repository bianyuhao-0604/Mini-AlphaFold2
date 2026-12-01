# Changelog

## Unreleased

- Added CUDA training and local A3M inference smoke coverage, including 256- and 384-residue inputs.
- Fixed L1 preprocessing, disjoint training and evaluation manifests, and numerical supervision.
- Synced Atom37 and chi tables from OpenFold while preserving mini-af2's existing residue encodings.

## 0.1.0 (M0 delivery, per design doc v2.4)
- Full mini-af2 implementation: embedder -> extra evoformer x2 (pair-only chain) ->
  main evoformer x8 -> IPA structure module x4 -> heads (distogram/pLDDT/masked-MSA/exp_resolved).
- Losses per design v2.4: FAPE(clamp 10A, per-residue distill mask), distogram (pair mask
  i!M & j!M), masked-MSA (15% bert mask, 22 classes), L_conf candidate A (stop-gradient
  computed lDDT-Ca, x100, 50-bin hard CE; candidate B stub behind config),
  exp_resolved (truth-only), violation (backbone-only, ramp 0->1.0 at 60% steps).
- MSA clustering: AF2-style agreement threshold (0.62 default, parity-gated),
  Nclust 128 / Nextra 256, per-recycle variants from dataloader (seed = sha256(sample, recycle_idx)).
- Two-level data plan: L0 raw gz -> L1 fp16 structure features; optional L2 cache.
- Leakage tooling: global canonical sequence library + provenance map + blake2b-128 hash index,
  CASP14 dual-path exclusion (PDB id for PDB pool; sequence search for distill pool),
  3-party linclust 30%/70%.
- Inference: three retrieval modes (aligned default / demo via ColabFold API behind --demo /
  strict jackhmmer-HHblits), recycling 2, chunked attention beyond 1024 res.
- Known scope limits (honest, per design doc): backbone-only coordinate output (N,CA,C,O);
  distogram/pseudo-beta use CA until openfold constants are synced (CB path behind
  constants.HAS_OPENFOLD_CONSTANTS); constants fallback tables are parity-gated placeholders.
- Parameter estimate (analytic, tests/test_config_and_budgets.py): ~2.0M (target band 1.5-4.5M).
