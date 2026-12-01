import pytest

torch = pytest.importorskip("torch")
from mini_af2.model.mini_af2 import MiniAF2  # noqa: E402
from tests.test_torch_model import tiny_batch, tiny_cfg  # noqa: E402


def test_overfit_smoke_loss_decreases():
    cfg = tiny_cfg()
    torch.manual_seed(0)
    model = MiniAF2(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    batch = tiny_batch()
    losses = []
    for _ in range(30):
        out = model(batch, recycle_iters=1)
        loss = out["distogram"].float().pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0] * 0.9, f"loss did not decrease: {losses[:3]} -> {losses[-3:]}"


def test_training_batch_loss_runs():
    from mini_af2.loss.total import total_loss_b
    cfg = tiny_cfg()
    model = MiniAF2(cfg)
    batch = tiny_batch()
    loss_cfg = {"fape_weight": 0.5, "aux_weight": 0.5, "dist_weight": 0.3,
                "masked_msa_weight": 2.0, "conf_weight": 0.01, "exp_resolved_weight": 0.01,
                "violation_weight": 1.0, "violation_ramp": True, "violation_ramp_start_frac": 0.6,
                "fape_clamp": 10.0, "bert_mask_rate": 0.15, "conf": {"candidate": "A"}}
    out = model(batch, recycle_iters=1)
    loss, terms = total_loss_b(out, batch, 0, cfg, loss_cfg, step_frac=0.8)
    assert loss is not None and torch.isfinite(loss)
    assert set(terms) == {"fape", "dist", "masked_msa", "conf", "exp_resolved", "violation", "aux"}
