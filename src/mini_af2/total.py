"""Deprecated alias for :mod:`mini_af2.loss.total` (compatibility shim only).

This module used to be a stale, divergent copy of ``loss/total.py``: it imported
``mini_af2.distogram`` / ``mini_af2.fape`` (which never existed), so
``import mini_af2.total`` raised ``ImportError``, and it kept an older, broken
``_pred_backbone`` einsum. Nothing in the project imported it.

It now forwards to the single source of truth so that any external caller that
still does ``from mini_af2.total import total_loss_b`` keeps working. New code
must import from :mod:`mini_af2.loss.total`.
"""
import warnings

from .loss.total import _pred_backbone, total_loss_b

__all__ = ["_pred_backbone", "total_loss_b"]

warnings.warn(
    "mini_af2.total is deprecated; import from mini_af2.loss.total instead",
    DeprecationWarning,
    stacklevel=2,
)
