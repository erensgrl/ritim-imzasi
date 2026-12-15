"""Sequence encoders (B4, contract 5.3)."""

import torch.nn.functional as F
from torch import Tensor, nn


class LSTMEncoder(nn.Module):
    """LSTM encoder that maps a normalized sequence to an L2-normalized embedding."""

    def __init__(
        self,
        hidden: int,
        layers: int,
        dropout: float,
        emb_dim: int,
        bidirectional: bool = False,
        pooling: str = "last",
    ) -> None:
        """Creates the encoder.

        Args:
            hidden: LSTM hidden size (config ``model.hidden``).
            layers: Number of LSTM layers (``model.layers``).
            dropout: Dropout probability (``model.dropout``).
            emb_dim: Output embedding size (``model.emb_dim``).
            bidirectional: Use a bidirectional LSTM (``model.bidirectional``).
            pooling: 'last' or 'mean' over time steps (``model.pooling``).
        """
        super().__init__()
        if pooling not in ("last", "mean"):
            raise ValueError(f"pooling must be 'last' or 'mean', got {pooling!r}")

        self.pooling = pooling
        rnn_dropout = float(dropout) if layers > 1 else 0.0
        self.rnn = nn.LSTM(
            input_size=3,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=rnn_dropout,
            bidirectional=bidirectional,
        )
        out_dim = hidden * (2 if bidirectional else 1)
        self.drop = nn.Dropout(float(dropout))
        self.proj = nn.Linear(out_dim, emb_dim)

    def forward(self, x: Tensor) -> Tensor:
        """Encodes a batch.

        Args:
            x: (B, 11, 3) float32, NORMALIZED.

        Returns:
            (B, emb_dim) float32, L2-normalized.
        """
        out, _ = self.rnn(x)
        pooled = out[:, -1, :] if self.pooling == "last" else out.mean(dim=1)
        emb = self.proj(self.drop(pooled))
        return F.normalize(emb, p=2, dim=-1)


class GRUEncoder(nn.Module):
    """GRU encoder; same signature and behavior as :class:`LSTMEncoder`."""

    def __init__(
        self,
        hidden: int,
        layers: int,
        dropout: float,
        emb_dim: int,
        bidirectional: bool = False,
        pooling: str = "last",
    ) -> None:
        """Creates the encoder.

        Args:
            hidden: GRU hidden size (config ``model.hidden``).
            layers: Number of GRU layers (``model.layers``).
            dropout: Dropout probability (``model.dropout``).
            emb_dim: Output embedding size (``model.emb_dim``).
            bidirectional: Use a bidirectional GRU (``model.bidirectional``).
            pooling: 'last' or 'mean' over time steps (``model.pooling``).
        """
        super().__init__()
        if pooling not in ("last", "mean"):
            raise ValueError(f"pooling must be 'last' or 'mean', got {pooling!r}")

        self.pooling = pooling
        rnn_dropout = float(dropout) if layers > 1 else 0.0
        self.rnn = nn.GRU(
            input_size=3,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=rnn_dropout,
            bidirectional=bidirectional,
        )
        out_dim = hidden * (2 if bidirectional else 1)
        self.drop = nn.Dropout(float(dropout))
        self.proj = nn.Linear(out_dim, emb_dim)

    def forward(self, x: Tensor) -> Tensor:
        """Encodes a batch.

        Args:
            x: (B, 11, 3) float32, NORMALIZED.

        Returns:
            (B, emb_dim) float32, L2-normalized.
        """
        out, _ = self.rnn(x)
        pooled = out[:, -1, :] if self.pooling == "last" else out.mean(dim=1)
        emb = self.proj(self.drop(pooled))
        return F.normalize(emb, p=2, dim=-1)


class MLPEncoder(nn.Module):
    """MLP encoder: flattens to 33 inputs, 33 -> 128 -> 64 -> emb_dim.

    The 33 inputs include the two zeros of row t = 0 (contract 5.3).
    """

    def __init__(self, emb_dim: int, dropout: float) -> None:
        """Creates the encoder.

        Args:
            emb_dim: Output embedding size (``model.emb_dim``).
            dropout: Dropout probability (``model.dropout``).
        """
        super().__init__()
        p = float(dropout)
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(33, 128),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(64, emb_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Encodes a batch.

        Args:
            x: (B, 11, 3) float32, NORMALIZED.

        Returns:
            (B, emb_dim) float32, L2-normalized.
        """
        emb = self.net(x)
        return F.normalize(emb, p=2, dim=-1)


def build_encoder(model_cfg: dict) -> nn.Module:
    """Builds the encoder named by ``model_cfg['encoder']`` ('lstm' | 'gru' | 'mlp').

    Args:
        model_cfg: The config's ``model`` block.

    Returns:
        An untrained encoder module.
    """
    kind = str(model_cfg["encoder"]).lower()
    if kind == "lstm":
        return LSTMEncoder(
            hidden=int(model_cfg["hidden"]),
            layers=int(model_cfg["layers"]),
            dropout=float(model_cfg.get("dropout", 0.0)),
            emb_dim=int(model_cfg["emb_dim"]),
            bidirectional=bool(model_cfg.get("bidirectional", False)),
            pooling=str(model_cfg.get("pooling", "last")),
        )
    if kind == "gru":
        return GRUEncoder(
            hidden=int(model_cfg["hidden"]),
            layers=int(model_cfg["layers"]),
            dropout=float(model_cfg.get("dropout", 0.0)),
            emb_dim=int(model_cfg["emb_dim"]),
            bidirectional=bool(model_cfg.get("bidirectional", False)),
            pooling=str(model_cfg.get("pooling", "last")),
        )
    if kind == "mlp":
        return MLPEncoder(
            emb_dim=int(model_cfg["emb_dim"]),
            dropout=float(model_cfg.get("dropout", 0.0)),
        )
    raise ValueError(f"Unsupported encoder type: {model_cfg['encoder']!r}")
