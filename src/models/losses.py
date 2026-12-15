"""Metric-learning losses (B4; adversarial term B6; contract 5.3).

Skeleton: bodies are written by the owners. ``labels`` are integer user ids within the batch;
a forgery is a negative only for its own target.
"""

from torch import Tensor


def batch_hard_triplet_loss(emb: Tensor, labels: Tensor, margin: float) -> Tensor:
    """Batch-hard triplet loss.

    Args:
        emb: (B, emb_dim) float32, L2-normalized embeddings.
        labels: (B,) int64 user ids.
        margin: Triplet margin (config `loss.margin`).

    Returns:
        Scalar loss tensor.
    """
    raise NotImplementedError


def contrastive_loss(emb: Tensor, labels: Tensor, margin: float) -> Tensor:
    """Contrastive loss over all pairs in the batch.

    Args:
        emb: (B, emb_dim) float32, L2-normalized embeddings.
        labels: (B,) int64 user ids.
        margin: Margin for negative pairs (config `loss.margin`).

    Returns:
        Scalar loss tensor.
    """
    raise NotImplementedError


def adversarial_triplet_loss(
    emb: Tensor,
    labels: Tensor,
    forgery_emb: Tensor,
    forgery_labels: Tensor,
    margin: float,
) -> Tensor:
    """For each forgery f of user u: max(0, margin + d(a, p) - d(a, f)), a and p genuine of u.

    Args:
        emb: (B, emb_dim) float32, L2-normalized genuine embeddings.
        labels: (B,) int64 user ids of the genuine samples.
        forgery_emb: (F, emb_dim) float32, L2-normalized forgery embeddings.
        forgery_labels: (F,) int64 target user ids of the forgeries.
        margin: Margin (config `defense.margin`).

    Returns:
        Scalar loss tensor.
    """
    raise NotImplementedError
