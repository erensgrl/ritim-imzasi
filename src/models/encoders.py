"""Sequence encoders. Owner: B4 (Ayberk). Contract section 5.3.

Every encoder maps a NORMALIZED (B, 11, 3) batch to (B, emb_dim) L2-normalized embeddings.
"""

from torch import Tensor, nn


class LSTMEncoder(nn.Module):
    """LSTM -> last step of the top layer (pooling "last") or time mean ("mean") -> Linear -> L2."""

    def __init__(
        self,
        hidden: int,
        layers: int,
        dropout: float,
        emb_dim: int,
        bidirectional: bool = False,
        pooling: str = "last",
    ) -> None:
        super().__init__()
        raise NotImplementedError("B4")

    def forward(self, x: Tensor) -> Tensor:
        """x: (B, 11, 3) normalized -> (B, emb_dim), L2-normalized."""
        raise NotImplementedError("B4")


class GRUEncoder(nn.Module):
    """Same structure and signature as LSTMEncoder, with a GRU."""

    def __init__(
        self,
        hidden: int,
        layers: int,
        dropout: float,
        emb_dim: int,
        bidirectional: bool = False,
        pooling: str = "last",
    ) -> None:
        super().__init__()
        raise NotImplementedError("B4")

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError("B4")


class MLPEncoder(nn.Module):
    """Flattens the (11, 3) input to 33 values: 33 -> 128 -> 64 -> emb_dim -> L2."""

    def __init__(self, emb_dim: int, dropout: float) -> None:
        super().__init__()
        raise NotImplementedError("B4")

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError("B4")


def build_encoder(model_cfg: dict) -> nn.Module:
    """Builds the encoder named by model_cfg["encoder"] ("lstm", "gru" or "mlp")."""
    raise NotImplementedError("B4")
