"""Sequence encoders (B4, contract 5.3). Skeleton: bodies are written by the owner."""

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
            hidden: LSTM hidden size (config `model.hidden`).
            layers: Number of LSTM layers (`model.layers`).
            dropout: Dropout probability (`model.dropout`).
            emb_dim: Output embedding size (`model.emb_dim`).
            bidirectional: Use a bidirectional LSTM (`model.bidirectional`).
            pooling: 'last' or 'mean' over time steps (`model.pooling`).
        """
        super().__init__()
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        """Encodes a batch.

        Args:
            x: (B, 11, 3) float32, NORMALIZED.

        Returns:
            (B, emb_dim) float32, L2-normalized.
        """
        raise NotImplementedError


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
            hidden: GRU hidden size (config `model.hidden`).
            layers: Number of GRU layers (`model.layers`).
            dropout: Dropout probability (`model.dropout`).
            emb_dim: Output embedding size (`model.emb_dim`).
            bidirectional: Use a bidirectional GRU (`model.bidirectional`).
            pooling: 'last' or 'mean' over time steps (`model.pooling`).
        """
        super().__init__()
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        """Encodes a batch.

        Args:
            x: (B, 11, 3) float32, NORMALIZED.

        Returns:
            (B, emb_dim) float32, L2-normalized.
        """
        raise NotImplementedError


class MLPEncoder(nn.Module):
    """MLP encoder: flattens to 33 inputs, 33 -> 128 -> 64 -> emb_dim.

    The 33 inputs include the two zeros of row t = 0 (contract 5.3).
    """

    def __init__(self, emb_dim: int, dropout: float) -> None:
        """Creates the encoder.

        Args:
            emb_dim: Output embedding size (`model.emb_dim`).
            dropout: Dropout probability (`model.dropout`).
        """
        super().__init__()
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        """Encodes a batch.

        Args:
            x: (B, 11, 3) float32, NORMALIZED.

        Returns:
            (B, emb_dim) float32, L2-normalized.
        """
        raise NotImplementedError


def build_encoder(model_cfg: dict) -> nn.Module:
    """Builds the encoder named by ``model_cfg['encoder']`` ('lstm' | 'gru' | 'mlp').

    Args:
        model_cfg: The config's `model` block.

    Returns:
        An untrained encoder module.
    """
    raise NotImplementedError
