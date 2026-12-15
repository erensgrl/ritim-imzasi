"""Siamese verifier (B4, contract 5.3 and 9.8)."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.data.sequence import normalize
from src.eval.verifier import Verifier
from src.models.encoders import build_encoder


class SiameseVerifier(Verifier):
    """Verifier built on a trained encoder.

    enroll: normalize -> embed -> mean -> L2-normalize -> template Tensor (emb_dim,).
    score: cosine similarity between the template and each probe embedding.
    """

    name = "siamese"

    def __init__(
        self,
        encoder: nn.Module,
        model_cfg: dict,
        norm_stats: dict,
        device: str = "cpu",
    ) -> None:
        """Creates the verifier.

        Args:
            encoder: Encoder from ``build_encoder(model_cfg)``.
            model_cfg: The config's ``model`` block.
            norm_stats: Contents of ``norm_stats.json`` (contract 4.2).
            device: 'cpu' or 'cuda'.
        """
        self.device = torch.device(device)
        self.encoder = encoder.to(self.device)
        self.encoder.eval()
        self.model_cfg = dict(model_cfg)
        self.norm_stats = dict(norm_stats)

    def enroll(self, X_enroll: np.ndarray) -> object:
        """Builds the template.

        Args:
            X_enroll: (k, 11, 3) float32, seconds, raw (not normalized).

        Returns:
            (emb_dim,) float32 Tensor, L2-normalized mean embedding.
        """
        arr = np.asarray(X_enroll, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1:] != (11, 3):
            raise ValueError(f"Expected X_enroll shape (k, 11, 3) with k >= 1, got {arr.shape}")

        normed = normalize(arr, self.norm_stats)
        x_t = torch.from_numpy(normed).to(device=self.device, dtype=torch.float32)

        self.encoder.eval()
        with torch.no_grad():
            emb = self.encoder(x_t)

        mean_emb = emb.mean(dim=0)
        return F.normalize(mean_emb, p=2, dim=0).detach().cpu().to(torch.float32)

    def score(self, template: object, X_probe: np.ndarray) -> np.ndarray:
        """Scores probes by cosine similarity.

        Args:
            template: Tensor returned by :meth:`enroll`.
            X_probe: (M, 11, 3) float32, seconds, raw (not normalized).

        Returns:
            (M,) float64 cosine similarities. HIGHER = more likely the genuine user.
        """
        if not isinstance(template, torch.Tensor):
            raise TypeError(f"Expected template to be a torch.Tensor, got {type(template)!r}")

        arr = np.asarray(X_probe, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[1:] != (11, 3):
            raise ValueError(f"Expected X_probe shape (M, 11, 3), got {arr.shape}")
        if arr.shape[0] == 0:
            return np.empty((0,), dtype=np.float64)

        normed = normalize(arr, self.norm_stats)
        x_t = torch.from_numpy(normed).to(device=self.device, dtype=torch.float32)
        tmpl = F.normalize(template.to(device=self.device, dtype=torch.float32), p=2, dim=0)

        self.encoder.eval()
        with torch.no_grad():
            probe_emb = self.encoder(x_t)

        scores = torch.mv(probe_emb, tmpl)
        return scores.detach().cpu().numpy().astype(np.float64)

    def save(self, run_dir: Path) -> None:
        """Writes ``run_dir/model.pt`` = {"state_dict", "model_cfg", "norm_stats"}.

        Args:
            run_dir: Run folder, ``RESULTS_RUNS / run_id``.
        """
        out_dir = Path(run_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": {k: v.detach().cpu() for k, v in self.encoder.state_dict().items()},
            "model_cfg": self.model_cfg,
            "norm_stats": self.norm_stats,
        }
        torch.save(payload, out_dir / "model.pt")

    @classmethod
    def load(cls, run_dir: Path) -> "SiameseVerifier":
        """Loads ``run_dir/model.pt`` with ``map_location="cpu"``.

        The encoder is rebuilt with ``build_encoder(model_cfg)`` from the stored ``model_cfg``.

        Args:
            run_dir: Run folder, ``RESULTS_RUNS / run_id``.

        Returns:
            The loaded verifier on CPU.
        """
        checkpoint = torch.load(Path(run_dir) / "model.pt", map_location="cpu", weights_only=False)
        model_cfg = checkpoint["model_cfg"]
        norm_stats = checkpoint["norm_stats"]
        encoder = build_encoder(model_cfg)
        encoder.load_state_dict(checkpoint["state_dict"])
        return cls(encoder=encoder, model_cfg=model_cfg, norm_stats=norm_stats, device="cpu")
