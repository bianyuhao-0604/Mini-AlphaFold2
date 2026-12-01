"""Cross entropy over the positions masked in the model input."""
import torch


def masked_msa_loss(logits, msa_classes, bert_mask):
    """Logits are (S, L, classes) and target classes and mask are (S, L)."""
    ce = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1).float(), msa_classes.flatten(), reduction="none")
    return ce.masked_fill(~bert_mask.flatten().bool(), 0).sum() / bert_mask.sum().clamp(min=1)
