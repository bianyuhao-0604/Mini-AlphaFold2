import json
from pathlib import Path

import pytest

from mini_af2.eval.lddt import lddt_ca_per_residue, lddt_pure_python
from mini_af2.features.a3m import parse_a3m
from mini_af2.infer.msa_client import _a3m_from_hits, _sto_to_a3m


def test_msa_hits_project_into_query_frame():
    hit = "hit\t2\t4\t1\t4\tC-DE\tCN-E"
    assert parse_a3m(_a3m_from_hits([hit], "ACDEF")) == [
        ("query", "ACDEF"), ("hit", "-Cn-E-")
    ]
    assert parse_a3m(_sto_to_a3m("query AC-DE\nhit ATQ-E\n//\n")) == [
        ("query", "ACDE"), ("hit", "ATq-E")
    ]


def test_torch_lddt_matches_reference():
    torch = pytest.importorskip("torch")
    true = torch.tensor([[0., 0., 0.], [3., 0., 0.], [6., 0., 0.]])
    pred = true.clone()
    pred[1, 0] += 0.75
    mask = torch.tensor([1., 1., 0.])
    for points in (true, pred):
        scores, valid = lddt_ca_per_residue(points, true, mask)
        assert valid.tolist() == [1., 1., 0.]
        assert scores.tolist() == lddt_pure_python(points.tolist(), true.tolist(), mask.tolist())


def test_rigid_point_sets_round_trip():
    torch = pytest.importorskip("torch")
    from mini_af2.model.rigids import inverse_transform, transform

    frames = torch.eye(3).repeat(2, 1, 1)
    translations = torch.randn(2, 3)
    points = torch.randn(2, 3, 3)
    torch.testing.assert_close(inverse_transform(frames, translations, transform(frames, translations, points)), points)


def test_filtered_manifest_excludes_pdb_and_distillation_hits(tmp_path, monkeypatch):
    import yaml

    from data import leakage_check

    records = [{"sample_id": "1ABC_A", "is_truth": True},
               {"sample_id": "still-train", "is_truth": True},
               {"sample_id": "distilled", "cluster_id": "hit.cluster", "is_truth": False}]
    manifest = tmp_path / "train.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in records))
    targets = tmp_path / "targets.txt"
    targets.write_text("1ABC ACDE\n")
    seq_lib = tmp_path / "seq_lib"
    seq_lib.mkdir()
    (seq_lib / "seqs.fasta").write_text(">hit_hash\nACDF\n")
    (seq_lib / "provenance.jsonl").write_text('{"h":"hit_hash","clusters":["hit.cluster"]}\n')
    config = yaml.safe_load(Path("configs/data.yaml").read_text())
    config["data"]["base_dir"] = str(tmp_path)
    config["data"]["casp14"]["target_list"] = str(targets)
    cfg = tmp_path / "data.yaml"
    cfg.write_text(yaml.safe_dump(config))

    def search(command, check):
        assert check and command[-2:] == ["--format-output", "target"]
        Path(command[4]).write_text("hit_hash\n")

    monkeypatch.setattr(leakage_check.subprocess, "run", search)
    output = tmp_path / "filtered.jsonl"
    assert leakage_check.main(["--config", str(cfg), "--manifest", str(manifest),
                               "--out-manifest", str(output)]) == 0
    assert json.loads(output.read_text()) == records[1]
    assert len(manifest.read_text().splitlines()) == 3


def test_eval_builder_writes_disjoint_training_manifest(tmp_path, monkeypatch):
    from data import build_eval_sets

    source = tmp_path / "manifest.jsonl"
    source.write_text("".join(json.dumps({"sample_id": f"sample{i}"}) + "\n" for i in range(5)))
    out = tmp_path / "eval"
    monkeypatch.setattr("sys.argv", ["build_eval_sets.py", "--l1-manifest", str(source),
                                     "--out-dir", str(out), "--val-limit", "2", "--external-limit", "1"])
    build_eval_sets.main()

    def ids(path):
        return {json.loads(line)["sample_id"] for line in path.read_text().splitlines()}

    train = ids(tmp_path / "manifest_train.jsonl")
    val = ids(out / "val_manifest.jsonl")
    external = ids(out / "external_manifest.jsonl")
    assert (len(train), len(val), len(external)) == (2, 2, 1)
    assert not (train & val or train & external or val & external)
    assert train | val | external == ids(source)


def test_masked_msa_hides_input_and_uses_same_loss_positions():
    torch = pytest.importorskip("torch")
    from mini_af2.config import load_model_cfg, load_yaml
    from mini_af2.features.feature_pipeline import build_batch
    from mini_af2.loss.masked_msa import masked_msa_loss

    data = load_yaml("configs/data.yaml")
    data["pipeline"].update(crop_train=6, crop_eval=6, nclust=2, nextra=1)
    sample = {"msa_seqs": ["ACDE"], "del_means": [[0] * 4], "aatype": [0, 1, 2, 3],
              "coords_bb": torch.zeros(4, 4, 3), "mask_bb": torch.ones(4, 4)}
    masked = build_batch(sample, load_model_cfg(), data, [1], train=True, bert_mask_rate=1)
    unmasked = build_batch(sample, load_model_cfg(), data, [1], train=False, bert_mask_rate=1)
    positions = masked["msa_bert_mask"][0]
    assert torch.equal(positions, masked["cluster_mask"][0].bool())
    assert positions.sum() == 4 and not unmasked["msa_bert_mask"].any()
    assert not masked["cluster_feat"][0, ..., :44][positions].any()
    assert unmasked["cluster_feat"][0, ..., :22][positions].any()
    classes = masked["msa_classes"][0]
    assert torch.equal(classes, unmasked["msa_classes"][0])
    logits = torch.randn(*classes.shape, 22)
    expected = torch.nn.functional.cross_entropy(logits[positions], classes[positions])
    torch.testing.assert_close(masked_msa_loss(logits, classes, positions), expected)


def test_ipa_is_invariant_to_global_rigid_motion():
    torch = pytest.importorskip("torch")
    from mini_af2.model.rigids import quat_to_rot
    from mini_af2.model.structure import InvariantPointAttention

    torch.manual_seed(17)
    ipa = InvariantPointAttention(8, 8, heads=2, scalar_dim=4, qk_points=2, value_points=2).eval()
    single, pair = torch.randn(1, 5, 8), torch.randn(1, 5, 5, 8)
    rotation, translation = quat_to_rot(torch.randn(1, 5, 4)), torch.randn(1, 5, 3)
    global_rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    global_translation = torch.tensor([3., -4., 7.])
    mask = torch.tensor([[1., 1., 1., 1., 0.]])
    reference = ipa(single, pair, (rotation, translation), mask)
    transformed = ipa(single, pair, (global_rotation @ rotation,
                                     translation @ global_rotation.T + global_translation), mask)
    torch.testing.assert_close(reference, transformed, atol=1e-4, rtol=0)
    assert not reference[:, -1].any()


def test_fape_residue_mask_with_four_residues():
    torch = pytest.importorskip("torch")
    from mini_af2.loss.fape import fape

    frames = (torch.eye(3).expand(2, 4, 3, 3), torch.zeros(2, 4, 3))
    target = torch.zeros(2, 4, 4, 3)
    pred = torch.ones_like(target)
    pred[:, 2:] *= 10
    residues = torch.tensor([[1., 1., 0., 0.], [1., 1., 0., 0.]])
    result = fape(frames, frames, pred, target, residues, torch.ones(2, 4, 4))
    torch.testing.assert_close(result, torch.tensor(3.).sqrt())


def test_distogram_uses_true_distances_and_excludes_invalid_ca():
    torch = pytest.importorskip("torch")
    from mini_af2.config import load_yaml
    from mini_af2.loss.distogram import true_distogram_bins
    from mini_af2.loss.total import total_loss_b

    target = torch.tensor([[0., 0., 0.], [3., 0., 0.], [6., 0., 0.], [9., 0., 0.]])
    pred = torch.tensor([[0., 0., 0.], [10., 0., 0.], [0., 0., 0.], [0., 0., 0.]])
    pred_bins = true_distogram_bins(torch.cdist(pred, pred))
    logits = torch.full((1, 4, 4, 64), -10.).scatter_(-1, pred_bins[None, ..., None], 10.)
    coords = target[None, :, None] + torch.tensor([[0., 1., 0.], [0., 0., 0.],
                                                   [0., 0., 1.], [1., 0., 0.]])[None, None]
    bb_mask = torch.ones(1, 4, 4)
    bb_mask[0, 2, 1] = 0
    batch = {"n_res": [4], "res_mask": torch.ones(1, 4), "bb_mask": bb_mask, "is_truth": [False],
             "coords_bb": coords, "teacher_plddt": torch.tensor([[90., 90., 90., 20.]])}
    outputs = {"distogram": logits, "rigid_final": (torch.eye(3).expand(1, 4, 3, 3), pred[None]),
               "plddt": torch.zeros(1, 4, 50)}
    loss_cfg = load_yaml("configs/model_mini.yaml")["loss"]
    _, terms = total_loss_b(outputs, batch, 0, None, loss_cfg, 1.)
    torch.testing.assert_close(terms["dist"], torch.tensor(10.))
    outputs["rigid_final"][1][0, 2:] = 75
    _, moved = total_loss_b(outputs, batch, 0, None, loss_cfg, 1.)
    for key in ("dist", "conf", "aux", "violation"):
        torch.testing.assert_close(terms[key], moved[key])
    outputs["rigid_final"][1][0, 2] = 0
    _, low_confidence_moved = total_loss_b(outputs, batch, 0, None, loss_cfg, 1.)
    torch.testing.assert_close(terms["fape"], low_confidence_moved["fape"])
