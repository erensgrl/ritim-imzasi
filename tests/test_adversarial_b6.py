"""Unit tests for B6 components: ForgeryMixSampler and adversarial_triplet_loss."""

import numpy as np
import torch

from src.data.samplers import ForgeryMixSampler
from src.models.losses import adversarial_triplet_loss


def test_forgery_mix_sampler_selects_only_batch_targets() -> None:
    forgery_targets = np.array(["s001", "s001", "s002", "s003", "s003", "s003"])
    sampler = ForgeryMixSampler(forgery_targets=forgery_targets, ratio=0.5, seed=123)

    batch_subjects = np.array(["s001", "s001", "s002", "s002"])
    picked = sampler.sample(batch_subjects)

    assert picked.shape == (2,)
    assert picked.dtype == np.int64
    assert set(forgery_targets[picked].tolist()).issubset({"s001", "s002"})


def test_adversarial_triplet_loss_penalizes_close_forgeries() -> None:
    labels = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
    forgery_labels = torch.tensor([0, 1], dtype=torch.int64)

    emb = torch.nn.functional.normalize(
        torch.tensor(
            [
                [1.0, 0.05, 0.0, 0.0],
                [0.98, -0.05, 0.0, 0.0],
                [0.0, 0.05, 1.0, 0.0],
                [0.0, -0.05, 0.98, 0.0],
            ],
            dtype=torch.float32,
        ),
        p=2,
        dim=-1,
    )

    # Forgeries far from their target users
    far_forg = torch.nn.functional.normalize(
        torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, -1.0]], dtype=torch.float32),
        p=2,
        dim=-1,
    )

    # Forgeries nearly identical to their target users (check gradient on leaf tensor)
    close_raw = torch.tensor(
        [[0.99, 0.02, 0.0, 0.0], [0.0, 0.02, 0.99, 0.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    close_forg = torch.nn.functional.normalize(close_raw, p=2, dim=-1)

    loss_far = adversarial_triplet_loss(emb, labels, far_forg, forgery_labels, margin=0.3)
    loss_close = adversarial_triplet_loss(emb, labels, close_forg, forgery_labels, margin=0.3)

    assert loss_far.ndim == 0
    assert float(loss_far.detach()) < float(loss_close.detach())
    loss_close.backward()
    assert close_raw.grad is not None
