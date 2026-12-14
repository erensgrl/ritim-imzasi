"""Metric-learning losses. Owner: B4, adversarial term B6 (Ayberk). Contract section 5.3.

`labels` are the integer user ids of the samples in the batch. Distances are Euclidean between
L2-normalized embeddings. A forgery is a negative only for its own target user.
"""

from torch import Tensor


def batch_hard_triplet_loss(emb: Tensor, labels: Tensor, margin: float) -> Tensor:
    """Batch-hard triplet loss: hardest positive and hardest negative per anchor."""
    raise NotImplementedError("B4")


def contrastive_loss(emb: Tensor, labels: Tensor, margin: float) -> Tensor:
    """Contrastive loss over all pairs in the batch."""
    raise NotImplementedError("B4")


def adversarial_triplet_loss(
    emb: Tensor,
    labels: Tensor,
    forgery_emb: Tensor,
    forgery_labels: Tensor,
    margin: float,
) -> Tensor:
    """For each forgery f of user u: max(0, margin + d(a, p) - d(a, f)), a, p genuine of u."""
    raise NotImplementedError("B6")
