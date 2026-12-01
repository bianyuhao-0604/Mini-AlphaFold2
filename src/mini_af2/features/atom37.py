"""Structure utilities — pure-python twins of the torch math (design §4.3; parity-gated).

Kept dependency-free (no numpy/torch) so mmCIF/data-prep code can build backbone frames.
Conventions differ from ``model/rigids.py`` on purpose: every function here returns plain
tuples/lists, and ``rigid_from_3_points`` returns R as **row** vectors [e1, e2, e3] while
the torch version returns the same frame as **columns** (R_torch == R_python.T).
``tests/test_features_atom37.py`` is the parity gate for both facts.
"""
import math


def normalize(v):
    n = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) or 1.0
    return (v[0] / n, v[1] / n, v[2] / n)


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def rigid_from_3_points(n, ca, c):
    """Gram-Schmidt backbone frame (openfold rigidfrom3points twin).

    Returns ``(R, t)`` where R is 3 **row** vectors ``[e1, e2, e3]`` (plain tuple of
    tuples) and ``t`` is the CA position: ``x_local = R @ (x_global - t)``.
    """
    e1 = normalize(sub(c, ca))
    v2 = sub(n, ca)
    u2 = sub(v2, (dot(v2, e1) * e1[0], dot(v2, e1) * e1[1], dot(v2, e1) * e1[2]))
    e2 = normalize(u2)
    e3 = cross(e1, e2)
    return [e1, e2, e3], ca


def apply_inverse(r, t, x):
    """x_local = R^T (x_global - t) with R rows [e1,e2,e3]; returns a plain tuple."""
    d = sub(x, t)
    return (dot(r[0], d), dot(r[1], d), dot(r[2], d))


def pseudo_beta_name(has_cb):
    """CA until openfold CB path is synced (registered deviation, design §4.2)."""
    return "CB" if has_cb else "CA"


def is_nmraudate(method):  # pragma: no cover - kept for symmetry with mmCIF filters
    return "NMR" in (method or "").upper()
