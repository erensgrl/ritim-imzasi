"""Unit tests for model components (B4, B6; contract 5.3 and 8)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.samplers import ForgeryMixSampler, PKSampler
from src.models.encoders import build_encoder
from src.models.losses import (
    adversarial_triplet_loss,
    batch_all_triplet_loss,
    batch_hard_triplet_loss,
    contrastive_loss,
)
from src.models.siamese import SiameseVerifier


def test_pk_sampler_yields_p_by_k_batches() -> None:
    subjects = np.array(["s001"] * 5 + ["s002"] * 5 + ["s003"] * 5 + ["s004"] * 5)
    sampler = PKSampler(subjects=subjects, P=3, K=2, seed=42)
    it = iter(sampler)

    batch = next(it)
    assert batch.shape == (6,)
    assert batch.dtype == np.int64
    assert len(set(batch.tolist())) == 6

    batch_subjects = subjects[batch]
    unique_in_batch, counts = np.unique(batch_subjects, return_counts=True)
    assert len(unique_in_batch) == 3
    assert np.all(counts == 2)


@pytest.mark.parametrize(
    "model_cfg",
    [
        {"encoder": "lstm", "hidden": 32, "layers": 1, "dropout": 0.1, "emb_dim": 16},
        {
            "encoder": "gru",
            "hidden": 32,
            "layers": 2,
            "dropout": 0.1,
            "emb_dim": 16,
            "bidirectional": True,
            "pooling": "mean",
        },
        {"encoder": "mlp", "dropout": 0.1, "emb_dim": 16},
    ],
)
def test_encoders_output_l2_normalized_embeddings(model_cfg: dict) -> None:
    encoder = build_encoder(model_cfg)
    x = torch.randn(4, 11, 3, dtype=torch.float32)
    emb = encoder(x)

    assert emb.shape == (4, 16)
    assert emb.dtype == torch.float32
    norms = torch.linalg.norm(emb, dim=-1)
    torch.testing.assert_close(norms, torch.ones(4), rtol=1e-5, atol=1e-5)


def test_metric_losses_backward_and_ordering() -> None:
    labels = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
    # Well-separated embeddings
    good_raw = torch.tensor(
        [
            [1.0, 0.05, 0.0, 0.0],
            [0.98, -0.05, 0.0, 0.0],
            [0.0, 0.05, 1.0, 0.0],
            [0.0, -0.05, 0.98, 0.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    good_emb = torch.nn.functional.normalize(good_raw, p=2, dim=-1)

    # Inverted embeddings (positives far, negatives close)
    bad_raw = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.99, 0.02, 0.0, 0.0],
            [0.02, 0.99, 0.0, 0.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    bad_emb = torch.nn.functional.normalize(bad_raw, p=2, dim=-1)

    t_good = batch_hard_triplet_loss(good_emb, labels, margin=0.3)
    t_bad = batch_hard_triplet_loss(bad_emb, labels, margin=0.3)
    assert t_good.ndim == 0
    assert float(t_good.detach()) < float(t_bad.detach())
    t_bad.backward()
    assert bad_raw.grad is not None

    c_good_in = good_emb.detach().requires_grad_(True)
    c_good = contrastive_loss(c_good_in, labels, margin=1.0)
    c_bad_in = bad_emb.detach().requires_grad_(True)
    c_bad = contrastive_loss(c_bad_in, labels, margin=1.0)
    assert c_good.ndim == 0
    assert float(c_good.detach()) < float(c_bad.detach())
    c_bad.backward()
    assert c_bad_in.grad is not None


def test_siamese_verifier_enroll_score_and_save_load(tmp_path: Path) -> None:
    model_cfg = {"encoder": "lstm", "hidden": 16, "layers": 1, "dropout": 0.0, "emb_dim": 8}
    norm_stats = {
        "mean": np.zeros((11, 3), dtype=np.float32).tolist(),
        "std": np.ones((11, 3), dtype=np.float32).tolist(),
        "clip": 5.0,
    }
    encoder = build_encoder(model_cfg)
    verifier = SiameseVerifier(encoder=encoder, model_cfg=model_cfg, norm_stats=norm_stats)

    rng = np.random.default_rng(7)
    enroll_x = rng.uniform(0.05, 0.25, size=(10, 11, 3)).astype(np.float32)
    probe_x = rng.uniform(0.05, 0.25, size=(5, 11, 3)).astype(np.float32)

    template = verifier.enroll(enroll_x)
    assert isinstance(template, torch.Tensor)
    assert template.shape == (8,)
    assert template.dtype == torch.float32
    torch.testing.assert_close(torch.linalg.norm(template), torch.tensor(1.0))

    scores_before = verifier.score(template, probe_x)
    assert scores_before.shape == (5,)
    assert scores_before.dtype == np.float64
    assert np.all(np.isfinite(scores_before))

    verifier.save(tmp_path)
    assert (tmp_path / "model.pt").exists()

    loaded = SiameseVerifier.load(tmp_path)
    scores_after = loaded.score(template, probe_x)
    np.testing.assert_allclose(scores_before, scores_after, rtol=1e-6, atol=1e-6)


LOSS_FNS = {
    "triplet": batch_hard_triplet_loss,
    "triplet_all": batch_all_triplet_loss,
    "contrastive": contrastive_loss,
}


@pytest.mark.parametrize("loss_type", sorted(LOSS_FNS))
def test_losses_decrease_in_50_steps(loss_type: str) -> None:
    """Contract 8: on a small fixed batch, 50 Adam steps reduce each metric loss."""
    torch.manual_seed(0)
    model_cfg = {"encoder": "lstm", "hidden": 16, "layers": 1, "dropout": 0.0, "emb_dim": 8}
    encoder = build_encoder(model_cfg)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=0.01)
    loss_fn = LOSS_FNS[loss_type]

    gen = torch.Generator().manual_seed(1)
    centers = torch.randn(4, 1, 11, 3, generator=gen)
    x = (centers + 0.3 * torch.randn(4, 8, 11, 3, generator=gen)).reshape(32, 11, 3)
    labels = torch.arange(4).repeat_interleave(8)

    losses = []
    for _ in range(50):
        optimizer.zero_grad()
        loss = loss_fn(encoder(x), labels, margin=0.5)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))

    assert all(np.isfinite(losses))
    assert losses[-1] < losses[0]


def test_batch_all_triplet_matches_bruteforce() -> None:
    """Batch-all loss = mean of positive hinge terms over all valid (a, p, n) triplets."""
    gen = torch.Generator().manual_seed(3)
    emb = torch.nn.functional.normalize(torch.randn(9, 4, generator=gen), dim=1)
    labels = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 3])
    margin = 0.5

    terms = []
    for a in range(9):
        for p in range(9):
            if p == a or labels[p] != labels[a]:
                continue
            for n in range(9):
                if labels[n] == labels[a]:
                    continue
                d_ap = torch.linalg.norm(emb[a] - emb[p])
                d_an = torch.linalg.norm(emb[a] - emb[n])
                terms.append(float(torch.relu(d_ap - d_an + margin)))
    active = [t for t in terms if t > 1e-16]
    expected = sum(active) / max(len(active), 1)

    got = batch_all_triplet_loss(emb, labels, margin=margin)
    assert got.shape == ()
    assert float(got) == pytest.approx(expected, rel=1e-4, abs=1e-6)


def test_batch_all_triplet_zero_when_separated_and_degenerate_batches() -> None:
    """Zero loss for well-separated users; zero (no NaN) when no valid triplet exists."""
    gen = torch.Generator().manual_seed(4)
    centers = torch.eye(4)
    emb = centers.repeat_interleave(3, dim=0)
    labels = torch.arange(4).repeat_interleave(3)
    assert float(batch_all_triplet_loss(emb, labels, margin=0.2)) == pytest.approx(0.0, abs=1e-5)

    one_user = torch.nn.functional.normalize(torch.randn(4, 4, generator=gen), dim=1)
    loss = batch_all_triplet_loss(one_user, torch.zeros(4, dtype=torch.long), margin=0.2)
    assert float(loss) == 0.0


def test_batch_all_triplet_has_gradient_from_collapsed_start() -> None:
    """All embeddings equal (the batch-hard collapse point): loss = margin and gradient flows."""
    gen = torch.Generator().manual_seed(5)
    base = torch.nn.functional.normalize(torch.ones(1, 4), dim=1)
    emb = (base.repeat(8, 1) + 1e-3 * torch.randn(8, 4, generator=gen)).requires_grad_(True)
    labels = torch.arange(4).repeat_interleave(2)
    loss = batch_all_triplet_loss(emb, labels, margin=0.2)
    loss.backward()
    assert float(loss.detach()) == pytest.approx(0.2, abs=0.01)
    assert emb.grad is not None
    assert torch.isfinite(emb.grad).all()
    assert float(emb.grad.abs().sum()) > 0.0


def test_forgery_mix_sampler_selects_only_batch_targets_and_is_seeded() -> None:
    """B6: forgeries target only users in the batch; ratio sets the count; seed fixes them."""
    forgery_targets = np.array(["s001", "s001", "s002", "s003", "s003", "s003"])
    batch_subjects = np.array(["s001", "s001", "s002", "s002"])

    picked = ForgeryMixSampler(forgery_targets, ratio=0.5, seed=123).sample(batch_subjects)
    again = ForgeryMixSampler(forgery_targets, ratio=0.5, seed=123).sample(batch_subjects)

    assert picked.shape == (2,)
    assert picked.dtype == np.int64
    assert set(forgery_targets[picked].tolist()) <= {"s001", "s002"}
    np.testing.assert_array_equal(picked, again)


def test_forgery_mix_sampler_empty_cases() -> None:
    sampler = ForgeryMixSampler(np.array(["s001", "s002"]), ratio=0.25, seed=0)
    assert sampler.sample(np.array(["s009"] * 8)).shape == (0,)
    assert ForgeryMixSampler(np.array(["s001"]), ratio=0.0, seed=0).sample(
        np.array(["s001"] * 8)
    ).shape == (0,)


def test_adversarial_triplet_loss_matches_bruteforce() -> None:
    """B6: mean of positive hinge terms over all (a, p, f) with f targeting a's user."""
    gen = torch.Generator().manual_seed(7)
    emb = torch.nn.functional.normalize(torch.randn(6, 4, generator=gen), dim=1)
    labels = torch.tensor([0, 0, 0, 1, 1, 2])
    forg = torch.nn.functional.normalize(torch.randn(4, 4, generator=gen), dim=1)
    forg_labels = torch.tensor([0, 1, 1, 2])
    margin = 0.5

    terms = []
    for a in range(6):
        for p in range(6):
            if p == a or labels[p] != labels[a]:
                continue
            for f in range(4):
                if forg_labels[f] != labels[a]:
                    continue
                d_ap = torch.linalg.norm(emb[a] - emb[p])
                d_af = torch.linalg.norm(emb[a] - forg[f])
                terms.append(float(torch.relu(margin + d_ap - d_af)))
    active = [t for t in terms if t > 1e-16]
    expected = sum(active) / max(len(active), 1)

    got = adversarial_triplet_loss(emb, labels, forg, forg_labels, margin=margin)
    assert float(got) == pytest.approx(expected, rel=1e-4, abs=1e-6)


def test_adversarial_triplet_loss_penalizes_close_forgeries() -> None:
    """B6: forgeries near their target cost more than far ones; gradient reaches them."""
    labels = torch.tensor([0, 0, 1, 1])
    forg_labels = torch.tensor([0, 1])
    emb = torch.nn.functional.normalize(
        torch.tensor(
            [[1.0, 0.05, 0, 0], [0.98, -0.05, 0, 0], [0, 0.05, 1.0, 0], [0, -0.05, 0.98, 0]]
        ),
        dim=1,
    )
    far = torch.nn.functional.normalize(torch.tensor([[0.0, 0, 0, 1], [0.0, 0, 0, -1]]), dim=1)
    close_raw = torch.tensor([[0.99, 0.02, 0, 0], [0, 0.02, 0.99, 0]], requires_grad=True)
    close = torch.nn.functional.normalize(close_raw, dim=1)

    loss_far = adversarial_triplet_loss(emb, labels, far, forg_labels, margin=0.3)
    loss_close = adversarial_triplet_loss(emb, labels, close, forg_labels, margin=0.3)
    assert float(loss_far) == pytest.approx(0.0, abs=1e-6)
    assert float(loss_close.detach()) > 0.0
    loss_close.backward()
    assert close_raw.grad is not None and float(close_raw.grad.abs().sum()) > 0.0

    no_forgery = adversarial_triplet_loss(emb, labels, far[:0], forg_labels[:0], margin=0.3)
    assert float(no_forgery) == 0.0
