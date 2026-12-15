"""Figure helpers for the report (B5, contract 7.3).

Every figure is a 300 dpi PNG with Turkish axis labels, and every method keeps the same color
in every figure (``METHOD_COLORS``, fixed order, never cycled).
"""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

logger = logging.getLogger(__name__)

DPI: int = 300

# Display order of the report's methods (rows of every table and figure).
METHOD_ORDER: tuple[str, ...] = (
    "manhattan",
    "mahalanobis",
    "ocsvm",
    "abl_mlp",
    "abl_gru",
    "lstm_best",
    "lstm_defense",
    "abl_contrastive",
    "abl_triplet_hard",
)
METHOD_LABELS: dict[str, str] = {
    "manhattan": "Manhattan (ölçekli)",
    "mahalanobis": "Mahalanobis",
    "ocsvm": "OCSVM",
    "abl_mlp": "Siamese MLP",
    "abl_gru": "Siamese GRU",
    "lstm_best": "Siamese LSTM",
    "lstm_defense": "Siamese LSTM + savunma",
    "abl_contrastive": "Siamese LSTM, contrastive",
    "abl_triplet_hard": "Siamese LSTM, batch-hard triplet",
}
# Validated categorical palette (light surface), assigned in fixed slot order.
METHOD_COLORS: dict[str, str] = {
    "manhattan": "#257de0",
    "mahalanobis": "#f47230",
    "ocsvm": "#00b894",
    "abl_mlp": "#f2a600",
    "abl_gru": "#ee7fac",
    "lstm_best": "#008a17",
    "lstm_defense": "#6a4ce2",
    "abl_contrastive": "#ec4647",
    "abl_triplet_hard": "#666666",
}
SOURCE_LABELS: dict[str, str] = {
    "genuine": "Gerçek",
    "zero_effort": "Zero-effort sahte",
    "forgery_stat": "İstatistiksel sahte",
    "forgery_gan": "GAN sahte",
    "mimic": "İnsan taklidi",
}
SOURCE_COLORS: dict[str, str] = {
    "genuine": "#257de0",
    "zero_effort": "#f47230",
    "forgery_stat": "#00b894",
    "forgery_gan": "#f2a600",
    "mimic": "#ee7fac",
}
TEXT_SECONDARY: str = "#666666"
GRID_COLOR: str = "#e5e5e5"


def label(run_id: str) -> str:
    """Turkish display name of a run, or the run id itself."""
    return METHOD_LABELS.get(run_id, run_id)


def color(run_id: str) -> str:
    """Fixed color of a run; unknown runs are drawn in secondary gray."""
    return METHOD_COLORS.get(run_id, TEXT_SECONDARY)


def _style(ax: plt.Axes) -> None:
    """Recessive grid and axes."""
    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("Wrote %s", path)
    return path


def det_points(genuine: np.ndarray, impostor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FAR and FRR along all thresholds (accept if ``score >= threshold``).

    Args:
        genuine: (G,) genuine scores.
        impostor: (I,) impostor scores.

    Returns:
        (far, frr), each (T,) float64 in [0, 1].
    """
    labels = np.concatenate([np.ones(len(genuine)), np.zeros(len(impostor))])
    scores = np.concatenate([np.asarray(genuine, float), np.asarray(impostor, float)])
    far, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    return far, 1.0 - tpr


def plot_training_curves(log: pd.DataFrame, run_id: str, path: Path) -> Path:
    """Training loss and validation EER per epoch (two panels, one axis each).

    Args:
        log: ``train_log.csv`` with columns ``epoch, train_loss, val_eer``.
        run_id: Run shown, for the title and color.
        path: Output PNG.

    Returns:
        ``path``.
    """
    best = log.loc[log["val_eer"].idxmin()]
    fig, (ax_loss, ax_eer) = plt.subplots(1, 2, figsize=(10, 3.6))
    ax_loss.plot(log["epoch"], log["train_loss"], color=color(run_id), linewidth=2)
    ax_loss.set_title("Eğitim kaybı")
    ax_loss.set_ylabel("Kayıp")
    ax_eer.plot(log["epoch"], log["val_eer"], color=color(run_id), linewidth=2)
    ax_eer.plot(best["epoch"], best["val_eer"], "o", color=color(run_id), markersize=8)
    ax_eer.annotate(
        f"en iyi: {best['val_eer']:.3f} (epoch {int(best['epoch'])})",
        (best["epoch"], best["val_eer"]),
        textcoords="offset points",
        xytext=(-6, 24),
        ha="right",
        color="#191919",
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none"},
    )
    ax_eer.set_title("Doğrulama EER'si")
    ax_eer.set_ylabel("EER")
    for ax in (ax_loss, ax_eer):
        ax.set_xlabel("Epoch")
        _style(ax)
    fig.suptitle(label(run_id))
    fig.tight_layout()
    return _save(fig, path)


def plot_det(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path) -> Path:
    """DET curves (normal-deviate axes) of several methods.

    Args:
        curves: ``run_id -> (genuine scores, impostor scores)``, in legend order.
        path: Output PNG.

    Returns:
        ``path``.
    """
    ticks = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6])
    eps = 1e-4
    fig, ax = plt.subplots(figsize=(5.5, 5.2))
    for run_id, (genuine, impostor) in curves.items():
        far, frr = det_points(genuine, impostor)
        ax.plot(
            norm.ppf(np.clip(far, eps, 1 - eps)),
            norm.ppf(np.clip(frr, eps, 1 - eps)),
            color=color(run_id),
            linewidth=2,
            label=label(run_id),
        )
    lim = norm.ppf([0.005, 0.7])
    ax.plot(lim, lim, color="#bbbbbb", linewidth=1, linestyle="--", label="EER doğrusu")
    ax.set_xticks(norm.ppf(ticks), [f"{t:g}" for t in ticks])
    ax.set_yticks(norm.ppf(ticks), [f"{t:g}" for t in ticks])
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Yanlış kabul oranı (FAR)")
    ax.set_ylabel("Yanlış ret oranı (FRR)")
    ax.set_title("DET eğrileri, test (gerçek ve zero-effort)")
    ax.legend(frameon=False, loc="upper right")
    _style(ax)
    fig.tight_layout()
    return _save(fig, path)


def plot_score_hist(scores: pd.DataFrame, threshold: float, run_id: str, path: Path) -> Path:
    """Score distribution of each probe source, with the decision threshold.

    Args:
        scores: ``scores_<split>.csv`` rows.
        threshold: τ used on that split.
        run_id: Run shown.
        path: Output PNG.

    Returns:
        ``path``.
    """
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bins = np.linspace(scores["score"].min(), scores["score"].max(), 40)
    for source in SOURCE_LABELS:
        values = scores.loc[scores["probe_source"] == source, "score"]
        if values.empty:
            continue
        ax.hist(
            values,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2,
            color=SOURCE_COLORS[source],
            label=f"{SOURCE_LABELS[source]} (n={len(values)})",
        )
    ax.axvline(threshold, color="#191919", linewidth=1.5, linestyle="--")
    ax.annotate(
        f"eşik τ = {threshold:.3f}",
        (threshold, ax.get_ylim()[1] * 0.6),
        xytext=(-6, 0),
        textcoords="offset points",
        ha="right",
        color="#191919",
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none"},
    )
    ax.set_xlabel("Skor (yüksek = gerçek)")
    ax.set_ylabel("Yoğunluk")
    ax.set_title(f"{label(run_id)}: kaynağa göre skor dağılımı, test")
    ax.legend(frameon=False, loc="upper left")
    _style(ax)
    fig.tight_layout()
    return _save(fig, path)


def plot_robustness(table: pd.DataFrame, path: Path) -> Path:
    """ASR bars: one panel per attack, one bar per method in the method's color.

    Args:
        table: Columns ``run_id``, ``attack``, ``asr`` (one row per method and attack).
        path: Output PNG.

    Returns:
        ``path``.
    """
    attacks = [a for a in SOURCE_LABELS if a in set(table["attack"])]
    if not attacks:
        raise ValueError("no attack results to plot")
    fig, axes = plt.subplots(
        1, len(attacks), figsize=(4.8 * len(attacks), 4.2), squeeze=False, sharey=True
    )
    for ax, attack in zip(axes[0], attacks, strict=True):
        rows = table[table["attack"] == attack].copy()
        rows["order"] = [
            METHOD_ORDER.index(r) if r in METHOD_ORDER else len(METHOD_ORDER)
            for r in rows["run_id"]
        ]
        rows = rows.sort_values("order")
        y = np.arange(len(rows))[::-1]
        ax.barh(
            y,
            rows["asr"],
            height=0.7,
            color=[color(r) for r in rows["run_id"]],
            edgecolor="white",
            linewidth=2,
        )
        for yi, value in zip(y, rows["asr"], strict=True):
            ax.text(value + 0.01, yi, f"{value:.2f}", va="center", color="#191919")
        ax.set_yticks(y, [label(r) for r in rows["run_id"]])
        ax.set_xlim(0, 1)
        ax.set_xlabel("Saldırı başarı oranı (ASR)")
        ax.set_title(SOURCE_LABELS[attack])
        _style(ax)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Test kümesinde saldırı başarı oranı (eşik: doğrulama EER eşiği)")
    fig.tight_layout()
    return _save(fig, path)
