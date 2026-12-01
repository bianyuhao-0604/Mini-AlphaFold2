"""Sample-level derived seeds (design §3/§10): sha256(base|sample_id|recycle_idx) -> uint32."""
import hashlib


def derive_seed(base_seed, sample_id, recycle_idx):
    h = hashlib.sha256(f"{base_seed}|{sample_id}|{recycle_idx}".encode()).digest()
    return int.from_bytes(h[:4], "big")
