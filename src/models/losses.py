"""Metric-learning losses (B4; adversarial term B6; contract 5.3).

``labels`` are integer user ids within the batch; a forgery is a negative only for its own target.
"""

import torch
import torch.nn.functional as F
from torch import Tensor


def _pairwise_euclidean(emb: Tensor) -> tuple[Tensor, Tensor]:
    """Computes squared and gradient-safe Euclidean distance matrices."""
    dist_sq = torch.cdist(emb, emb, p=2).pow(2)
    dist = torch.sqrt(dist_sq + 1e-12)
    return dist, dist_sq


def batch_hard_triplet_loss(emb: Tensor, labels: Tensor, margin: float) -> Tensor:
    """Batch-hard triplet loss.

    Args:
        emb: (B, emb_dim) float32, L2-normalized embeddings.
        labels: (B,) int64 user ids.
        margin: Triplet margin (config ``loss.margin``).

    Returns:
        Scalar loss tensor.
    """
    n = labels.shape[0]
    if n < 2:
        return emb.sum() * 0.0

    dist, _ = _pairwise_euclidean(emb)
    eye = torch.eye(n, dtype=torch.bool, device=emb.device)
    same_user = labels.unsqueeze(0) == labels.unsqueeze(1)
    pos_mask = same_user & ~eye
    neg_mask = ~same_user

    hardest_pos, _ = dist.masked_fill(~pos_mask, -1.0).max(dim=1)
    hardest_neg, _ = dist.masked_fill(~neg_mask, float("inf")).min(dim=1)

    valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)
    if not valid.any():
        return emb.sum() * 0.0

    losses = F.relu(hardest_pos[valid] - hardest_neg[valid] + float(margin))
    return losses.mean()


def batch_all_triplet_loss(emb: Tensor, labels: Tensor, margin: float) -> Tensor:
    """Batch-all triplet loss (contract 6.1 ``loss.type: triplet_all``).

    Uses every valid (anchor, positive, negative) triplet in the batch and averages the loss
    over the triplets that still violate the margin. Unlike the batch-hard variant, it does not
    collapse when all embeddings start close together (observed for LSTM encoders, A5).

    Args:
        emb: (B, emb_dim) float32, L2-normalized embeddings.
        labels: (B,) int64 user ids.
        margin: Triplet margin (config ``loss.margin``).

    Returns:
        Scalar loss tensor; zero when no triplet violates the margin.
    """
    n = labels.shape[0]
    if n < 3:
        return emb.sum() * 0.0

    dist, _ = _pairwise_euclidean(emb)
    eye = torch.eye(n, dtype=torch.bool, device=emb.device)
    same_user = labels.unsqueeze(0) == labels.unsqueeze(1)
    pos_mask = same_user & ~eye
    neg_mask = ~same_user

    # (B, B, B) indexed [anchor, positive, negative].
    valid = pos_mask.unsqueeze(2) & neg_mask.unsqueeze(1)
    if not valid.any():
        return emb.sum() * 0.0

    triplets = dist.unsqueeze(2) - dist.unsqueeze(1) + float(margin)
    losses = F.relu(triplets[valid])
    n_active = (losses > 1e-16).sum().clamp_min(1)
    return losses.sum() / n_active


def contrastive_loss(emb: Tensor, labels: Tensor, margin: float) -> Tensor:
    """Contrastive loss over all pairs in the batch.

    Args:
        emb: (B, emb_dim) float32, L2-normalized embeddings.
        labels: (B,) int64 user ids.
        margin: Margin for negative pairs (config ``loss.margin``).

    Returns:
        Scalar loss tensor.
    """
    n = labels.shape[0]
    if n < 2:
        return emb.sum() * 0.0

    dist, dist_sq = _pairwise_euclidean(emb)
    triu_i, triu_j = torch.triu_indices(n, n, offset=1, device=emb.device)

    pair_dist = dist[triu_i, triu_j]
    pair_dist_sq = dist_sq[triu_i, triu_j]
    is_pos = labels[triu_i] == labels[triu_j]

    pos_loss = 0.5 * pair_dist_sq
    neg_loss = 0.5 * F.relu(float(margin) - pair_dist).pow(2)
    return torch.where(is_pos, pos_loss, neg_loss).mean()


def adversarial_triplet_loss(
    emb: Tensor,
    labels: Tensor,
    forgery_emb: Tensor,
    forgery_labels: Tensor,
    margin: float,
) -> Tensor:
    """For each forgery f of user u: max(0, margin + d(a, p) - d(a, f)), a and p genuine of u.

    Uses every valid (anchor, positive, forgery) triplet, like ``batch_all_triplet_loss``
    (contract 9.15), and averages over the triplets that still violate the margin.

    Args:
        emb: (B, emb_dim) float32, L2-normalized genuine embeddings.
        labels: (B,) int64 user ids of the genuine samples.
        forgery_emb: (F, emb_dim) float32, L2-normalized forgery embeddings.
        forgery_labels: (F,) int64 target user ids of the forgeries (same id space as
            ``labels``).
        margin: Margin (config ``defense.margin``).

    Returns:
        Scalar loss tensor; zero when there is no forgery whose target has a positive pair.
    """
    zero = (emb.sum() + forgery_emb.sum()) * 0.0
    if forgery_emb.shape[0] == 0 or emb.shape[0] < 2:
        return zero

    n = labels.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=emb.device)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye  # (B, B) [a, p]
    target_mask = labels.unsqueeze(1) == forgery_labels.unsqueeze(0)  # (B, F) [a, f]

    # (B, B, F) indexed [anchor, positive, forgery].
    valid = pos_mask.unsqueeze(2) & target_mask.unsqueeze(1)
    if not valid.any():
        return zero

    dist_gg, _ = _pairwise_euclidean(emb)
    dist_gf = torch.sqrt(torch.cdist(emb, forgery_emb, p=2).pow(2) + 1e-12)
    triplets = dist_gg.unsqueeze(2) - dist_gf.unsqueeze(1) + float(margin)
    losses = F.relu(triplets[valid])
    n_active = (losses > 1e-16).sum().clamp_min(1)
    return losses.sum() / n_active
