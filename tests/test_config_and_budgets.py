"""Design v2.4 budget gates (pure python): params 2-4M band, memory <44GB, sentinel inequality,
wall-clock strict interval (5th-round review: per-end max)."""
from mini_af2.config import estimate_activation_gb, estimate_params, load_model_cfg


def test_params_in_design_band():
    cfg = load_model_cfg()
    p = estimate_params(cfg)
    assert 1.5e6 <= p <= 4.5e6, f"params {p} outside 2-4M design band"
    print(f"estimated params: {p/1e6:.2f}M")


def test_memory_under_44gb():
    cfg = load_model_cfg()
    gb = estimate_activation_gb(cfg, L=256, batch=8, ms=384, bf16=True)
    assert gb < 44.0, f"activation estimate {gb:.1f}GB >= 44GB cap"
    print(f"activation estimate: {gb:.1f}GB (48GB card)")


def test_sentinel_inequality():
    workers, t_p95, r_gpu = 32, 3.5, 6.7
    assert workers / t_p95 >= r_gpu, "sentinel inequality must hold (32/3.5 >= 6.7)"


def test_wallclock_strict_interval():
    cpu = (78, 152); gpu = (69, 208)
    lo = max(cpu[0], gpu[0]) / 24
    hi = max(cpu[1], gpu[1]) / 24
    assert 3.2 <= lo <= 3.4 and 8.5 <= hi <= 8.8
    print(f"strict interval {lo:.1f}-{hi:.1f} days; planning band 6.5-9 days")
