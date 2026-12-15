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

    Args:
        emb: (B, emb_dim) float32, L2-normalized genuine embeddings.
        labels: (B,) int64 user ids of the genuine samples.
        forgery_emb: (F, emb_dim) float32, L2-normalized forgery embeddings.
        forgery_labels: (F,) int64 target user ids of the forgeries.
        margin: Margin (config ``defense.margin``).

    Returns:
        Scalar loss tensor.
    """
    if forgery_emb.shape[0] == 0 or emb.shape[0] < 2:
        return (emb.sum() + forgery_emb.sum()) * 0.0

    b_size = emb.shape[0]
    eye = torch.eye(b_size, dtype=torch.bool, device=emb.device)
    same_genuine = labels.unsqueeze(0) == labels.unsqueeze(1)
    pos_mask = same_genuine & ~eye

    # Genuine-to-genuine distances (B, B) and genuine-to-forgery distances (B, F)
    dist_gg = torch.sqrt(torch.cdist(emb, emb, p=2).pow(2) + 1e-12)
    dist_gf = torch.sqrt(torch.cdist(emb, forgery_emb, p=2).pow(2) + 1e-12)

    # Hardest positive distance for each genuine anchor a
    hardest_pos, _ = dist_gg.masked_fill(~pos_mask, -1.0).max(dim=1)
    has_pos = pos_mask.any(dim=1)

    # Match each genuine anchor a with forgeries targeting the same user u
    target_match = (labels.unsqueeze(1) == forgery_labels.unsqueeze(0)) & has_pos.unsqueeze(1)
    if not target_match.any():
        return (emb.sum() + forgery_emb.sum()) * 0.0

    # Broadcast hardest_pos (B, 1) against dist_gf (B, F) over valid (anchor, forgery) pairs
    triplet_vals = F.relu(float(margin) + hardest_pos.unsqueeze(1) - dist_gf)
    return triplet_vals[target_match].mean()
