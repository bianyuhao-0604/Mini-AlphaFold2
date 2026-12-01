"""Rigid3d helpers: backbone frames from 3 points, inverse/apply, composition (SI Alg. 18-21 twins)."""
import torch


def rigid_from_3_points(n, ca, c):
    """n/ca/c: (...,3). Returns (R (...,3,3) columns [e1,e2,e3], t=CA)."""
    v1 = c - ca
    v2 = n - ca
    e1 = torch.nn.functional.normalize(v1, dim=-1)
    u2 = v2 - (v2 * e1).sum(-1, keepdim=True) * e1
    e2 = torch.nn.functional.normalize(u2, dim=-1)
    e3 = torch.cross(e1, e2, dim=-1)
    R = torch.stack([e1, e2, e3], dim=-1)          # columns => x_local = R^T (x - t)
    return R, ca


def transform(R, t, x):
    """x_global = R x_local + t (x: (...,3) or (...,P,3))."""
    if x.ndim == R.ndim:
        return torch.einsum("...ij,...pj->...pi", R, x) + t.unsqueeze(-2)
    return torch.einsum("...ij,...j->...i", R, x) + t


def inverse_transform(R, t, x):
    """x_local = R^T (x_global - t)."""
    if x.ndim == R.ndim:
        return torch.einsum("...ji,...pj->...pi", R, x - t.unsqueeze(-2))
    return torch.einsum("...ji,...j->...i", R, x - t)


def compose(R_a, t_a, R_b, t_b):
    """T_a ∘ T_b : apply b in b-frame then a."""
    return R_a @ R_b, transform(R_a, t_a, t_b)


def quat_to_rot(q):
    """(...,4) wxyz -> (...,3,3)."""
    q = torch.nn.functional.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).unflatten(-1, (3, 3))


def rot_geodesic_angle(R_pred, R_true):
    """Angle between rotations (rad); frames loss twin (v2.4 L_aux)."""
    Rt = R_pred.transpose(-1, -2) @ R_true
    cos = ((Rt.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7)
    return torch.acos(cos)
