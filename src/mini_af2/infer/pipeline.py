"""FASTA -> structure + pLDDT (design §7): recycling 2, chunked attention, B-factor = pLDDT (0-100)."""
import torch

from ..config import load_model_cfg
from ..model.mini_af2 import MiniAF2


def load_model(ckpt=None, device="cuda"):
    cfg = load_model_cfg()
    model = MiniAF2(cfg)
    if ckpt:
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(sd.get("model", sd))
    model.to(device).eval()
    return model, cfg


@torch.no_grad()
def predict(model, cfg, batch, device, recycle_iters=None):
    """`batch` may be a single unbatched feature dict (build_batch output) or already batched."""
    device = torch.device(device)
    if torch.is_tensor(batch.get("res_mask")) and batch["res_mask"].dim() == 1:
        batch = {k: (v.unsqueeze(0) if torch.is_tensor(v) and v.dim() >= 1 else v)
                 for k, v in batch.items()}
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model(batch, recycle_iters=recycle_iters)
    return out


def plddt_to_0_100(logits):
    bins = torch.linspace(0, 100, logits.shape[-1], device=logits.device)
    return logits.float().softmax(-1) @ bins


def backbone_coords(out, b=0):
    """(L,4,3) N/CA/C/O from the final rigid frames (same placement as the training loss)."""
    from ..loss.total import _pred_backbone
    R, t = out["rigid_final"]
    return _pred_backbone((R[b], t[b]), R.device)
