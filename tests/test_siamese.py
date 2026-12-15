"""Unit tests for B4 Siamese components: PKSampler, encoders, losses, and SiameseVerifier."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import src.data.sequence as seq_mod
import src.models.siamese as siamese_mod
from src.data.samplers import PKSampler
from src.models.encoders import build_encoder
from src.models.losses import batch_hard_triplet_loss, contrastive_loss
from src.models.siamese import SiameseVerifier


def _fallback_normalize(X: np.ndarray, stats: dict) -> np.ndarray:
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    clip = float(stats["clip"])
    safe_std = np.where(std == 0, np.float32(1.0), std)
    return np.clip((X - mean) / safe_std, -clip, clip).astype(np.float32)


@pytest.fixture(autouse=True)
def _ensure_normalize(monkeypatch: pytest.MonkeyPatch) -> None:
    probe = np.zeros((2, 11, 3), dtype=np.float32)
    dummy_stats = {
        "mean": np.zeros((11, 3), dtype=np.float32).tolist(),
        "std": np.ones((11, 3), dtype=np.float32).tolist(),
        "clip": 5.0,
    }
    try:
        seq_mod.normalize(probe, dummy_stats)
    except NotImplementedError:
        monkeypatch.setattr(siamese_mod, "normalize", _fallback_normalize)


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
