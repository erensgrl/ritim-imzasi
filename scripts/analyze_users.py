"""A6 error analysis: per-user results, paired comparisons and mimicry channels.

Answers questions 2-4 of A6 with tables in ``report/tables/``:

- ``per_user``: per-user test EER of every method (genuine vs zero-effort) next to the user's
  variability; the worst three users of ``lstm_best`` are marked.
- ``per_user_corr``: Spearman correlation between per-user EER and variability.
- ``paired``: pooled test EER of method pairs on the same users, with a paired bootstrap 95%
  CI of the difference (users resampled with replacement), per-user win counts and a
  Wilcoxon signed-rank p-value.
- ``mimic_channels``: only when ``collected.npz`` holds mimicry samples. Per channel (H, DD,
  UD), the mean distance of genuine, zero-effort and mimicry samples to the target's
  enrollment mean, and the share of the impostor-to-genuine gap that mimics closed.

Variability and channel distances are measured after the training-user normalization
(``norm_stats.json``), so every timing cell is in units of its training std.

Usage (from the repository root)::

    python -m scripts.analyze_users
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from scripts.collect_results import ROBUSTNESS, write_table
from src.data.sequence import normalize, to_flat31
from src.eval.metrics import compute_eer
from src.eval.plots import label
from src.eval.protocol import TargetSet, build_cmu_sets
from src.utils.config import load_config
from src.utils.io import load_npz
from src.utils.paths import (
    CMU_NPZ,
    COLLECTED_NPZ,
    CONFIGS,
    NORM_STATS_FILE,
    REPORT_TABLES,
    RESULTS_RUNS,
    SPLITS_FILE,
)

logger = logging.getLogger(__name__)

MAIN_RUN: str = "lstm_best"
WORST_N: int = 3
N_BOOT: int = 2000
SEED: int = 42
# (method A, method B, impostor source); the difference is reported as A - B.
PAIRS: tuple[tuple[str, str, str], ...] = (
    ("lstm_best", "manhattan", "zero_effort"),
    ("lstm_best", "mahalanobis", "zero_effort"),
    ("lstm_best", "ocsvm", "zero_effort"),
    ("abl_gru", "lstm_best", "zero_effort"),
    ("abl_mlp", "lstm_best", "zero_effort"),
    ("lstm_defense", "lstm_best", "zero_effort"),
    ("lstm_defense", "lstm_best", "forgery_stat"),
    ("lstm_defense", "manhattan", "forgery_stat"),
)
CHANNELS: tuple[str, ...] = ("H", "DD", "UD")  # columns of the (11, 3) standard sequence
SOURCE_HEADERS: dict[str, str] = {
    "zero_effort": "Zero-effort",
    "forgery_stat": "İstatistiksel sahte",
    "forgery_gan": "GAN sahte",
    "mimic": "İnsan taklidi",
}


def load_scores(runs_dir: Path, run_ids: tuple[str, ...], split: str) -> dict[str, pd.DataFrame]:
    """Reads ``scores_<split>.csv`` of each run that has one."""
    scores = {}
    for run_id in run_ids:
        path = runs_dir / run_id / f"scores_{split}.csv"
        if path.exists():
            scores[run_id] = pd.read_csv(path)
        else:
            logger.info("Missing %s; skipped", path)
    return scores


def _split_by_target(scores: pd.DataFrame, impostor: str) -> dict[str, tuple[np.ndarray, ...]]:
    """``target -> (genuine scores, impostor scores)`` for targets that have both."""
    out = {}
    for target, group in scores.groupby("target", sort=True):
        genuine = group.loc[group["probe_source"] == "genuine", "score"].to_numpy(float)
        attack = group.loc[group["probe_source"] == impostor, "score"].to_numpy(float)
        if genuine.size and attack.size:
            out[str(target)] = (genuine, attack)
    return out


def user_eers(scores: pd.DataFrame, impostor: str = "zero_effort") -> pd.Series:
    """Per-target EER of genuine vs ``impostor`` scores.

    Args:
        scores: Rows of ``scores_<split>.csv``.
        impostor: ``probe_source`` used as the negative class.

    Returns:
        EER per target (index ``target``, sorted).
    """
    pairs = _split_by_target(scores, impostor)
    return pd.Series(
        {t: compute_eer(g, i)[0] for t, (g, i) in pairs.items()}, name="eer", dtype=float
    )


def _z(X: np.ndarray, stats: dict) -> np.ndarray:
    """(N, 11, 3) seconds -> (N, 31) in training-std units."""
    return to_flat31(normalize(X, stats)).astype(np.float64)


def user_variability(sets: list[TargetSet], stats: dict) -> pd.DataFrame:
    """Within-user variability of each target in normalized units.

    ``intra_std`` is the mean over the 31 cells of the std of the genuine probes (sessions
    5-8); ``drift`` is the mean absolute gap between the genuine-probe mean and the
    enrollment mean, i.e. how far the user moved after enrollment.

    Args:
        sets: Target sets from ``build_cmu_sets``.
        stats: Contents of ``norm_stats.json``.

    Returns:
        Columns ``target, intra_std, drift``.
    """
    rows = []
    for s in sets:
        genuine = _z(s.probes["genuine"][0], stats)
        enroll = _z(s.X_enroll, stats)
        rows.append(
            {
                "target": s.target,
                "intra_std": float(genuine.std(axis=0).mean()),
                "drift": float(np.abs(genuine.mean(axis=0) - enroll.mean(axis=0)).mean()),
            }
        )
    return pd.DataFrame(rows, columns=["target", "intra_std", "drift"])


def per_user_table(scores: dict[str, pd.DataFrame], variability: pd.DataFrame) -> pd.DataFrame:
    """Per-user zero-effort EER of every method plus variability, worst users first.

    Args:
        scores: ``run_id -> scores`` (test split).
        variability: Output of ``user_variability``.

    Returns:
        Columns ``target, eer_<run_id>..., intra_std, drift, intra_rank, worst``; sorted by
        the EER of ``MAIN_RUN`` (descending) when present. ``intra_rank`` 1 is the most
        variable user; ``worst`` marks the ``WORST_N`` highest ``MAIN_RUN`` EERs.
    """
    df = variability.set_index("target")
    for run_id, run_scores in scores.items():
        df[f"eer_{run_id}"] = user_eers(run_scores)
    df["intra_rank"] = df["intra_std"].rank(ascending=False, method="min").astype(int)
    main_col = f"eer_{MAIN_RUN}"
    if main_col in df:
        df = df.sort_values(main_col, ascending=False)
        df["worst"] = [i < WORST_N for i in range(len(df))]
    else:
        df["worst"] = False
    eer_cols = [f"eer_{r}" for r in scores]
    cols = [*eer_cols, "intra_std", "drift", "intra_rank", "worst"]
    return df[cols].reset_index()


def corr_table(per_user: pd.DataFrame, run_ids: list[str]) -> pd.DataFrame:
    """Spearman correlation of per-user EER with ``intra_std`` and ``drift``."""
    rows = []
    for run_id in run_ids:
        col = f"eer_{run_id}"
        row = {"run_id": run_id, "method": label(run_id), "n_users": len(per_user)}
        for var in ("intra_std", "drift"):
            rho, p = spearmanr(per_user[col], per_user[var])
            row[f"rho_{var}"], row[f"p_{var}"] = float(rho), float(p)
        rows.append(row)
    return pd.DataFrame(rows)


def paired_bootstrap(
    scores_a: pd.DataFrame,
    scores_b: pd.DataFrame,
    impostor: str,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    """Compares two methods on the same targets with a paired user-level bootstrap.

    Each replicate draws the targets with replacement and recomputes both pooled EERs on the
    same draw, so the CI of ``eer_a - eer_b`` keeps the pairing.

    Args:
        scores_a: Scores of method A.
        scores_b: Scores of method B (same split).
        impostor: Negative class (``zero_effort`` or an attack).
        n_boot: Bootstrap replicates.
        seed: Seed of the resampling.

    Returns:
        ``n_users, eer_a, eer_b, diff, ci_low, ci_high`` (pooled EER), ``user_diff``,
        ``user_ci_low``, ``user_ci_high`` (mean per-user EER difference), ``a_better``,
        ``b_better``, ``ties`` (per-user counts) and ``wilcoxon_p``.

    Raises:
        ValueError: If the methods share fewer than two targets.
    """
    by_a = _split_by_target(scores_a, impostor)
    by_b = _split_by_target(scores_b, impostor)
    targets = sorted(set(by_a) & set(by_b))
    if len(targets) < 2:
        raise ValueError(f"need at least two common targets with {impostor!r} scores")
    n = len(targets)

    def pooled(by: dict, idx: np.ndarray) -> float:
        genuine = np.concatenate([by[targets[i]][0] for i in idx])
        attack = np.concatenate([by[targets[i]][1] for i in idx])
        return compute_eer(genuine, attack)[0]

    every = np.arange(n)
    eer_a, eer_b = pooled(by_a, every), pooled(by_b, every)
    user_a = np.array([compute_eer(*by_a[t])[0] for t in targets])
    user_b = np.array([compute_eer(*by_b[t])[0] for t in targets])
    user_diff = user_a - user_b

    rng = np.random.default_rng(seed)
    diffs, user_means = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[b] = pooled(by_a, idx) - pooled(by_b, idx)
        user_means[b] = user_diff[idx].mean()

    if np.allclose(user_diff, 0.0):
        p_value = 1.0
    else:
        p_value = float(wilcoxon(user_a, user_b).pvalue)
    return {
        "n_users": n,
        "eer_a": eer_a,
        "eer_b": eer_b,
        "diff": eer_a - eer_b,
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "user_diff": float(user_diff.mean()),
        "user_ci_low": float(np.percentile(user_means, 2.5)),
        "user_ci_high": float(np.percentile(user_means, 97.5)),
        "a_better": int((user_diff < 0).sum()),
        "b_better": int((user_diff > 0).sum()),
        "ties": int((user_diff == 0).sum()),
        "wilcoxon_p": p_value,
    }


def paired_table(
    scores: dict[str, pd.DataFrame], n_boot: int = N_BOOT, seed: int = SEED
) -> pd.DataFrame:
    """Runs ``paired_bootstrap`` for every pair of ``PAIRS`` whose scores exist."""
    rows = []
    for a, b, impostor in PAIRS:
        if a not in scores or b not in scores:
            logger.info("Pair %s vs %s skipped: scores missing", a, b)
            continue
        try:
            result = paired_bootstrap(scores[a], scores[b], impostor, n_boot, seed)
        except ValueError as err:
            logger.info("Pair %s vs %s (%s) skipped: %s", a, b, impostor, err)
            continue
        rows.append(
            {
                "method_a": a,
                "method_b": b,
                "comparison": f"{label(a)} − {label(b)}",
                "impostor": impostor,
                "impostor_label": SOURCE_HEADERS[impostor],
                **result,
                "ci": f"[{result['ci_low']:+.3f}, {result['ci_high']:+.3f}]",
                "wins": f"{result['a_better']} / {result['b_better']} / {result['ties']}",
            }
        )
    return pd.DataFrame(rows)


def _in_range(values: np.ndarray, bounds: list[int]) -> np.ndarray:
    return (values >= bounds[0]) & (values <= bounds[1])


def _channel_distance(Z: np.ndarray, ref: np.ndarray, channel: int) -> float:
    """Mean |Z - ref| over the keys of one channel; row 0 has no DD/UD and is left out."""
    rows = slice(0, 11) if channel == 0 else slice(1, 11)
    return float(np.abs(Z[:, rows, channel] - ref[rows, channel]).mean())


def mimic_channel_table(collected: dict[str, np.ndarray], proto: dict, stats: dict) -> pd.DataFrame:
    """Which channel do mimics match better: hold times (H) or transitions (DD, UD)? (A6 q4)

    For each target and channel, the mean distance to the target's enrollment mean (reps of
    ``enroll_reps``) is measured for the target's genuine probes, zero-effort impostors and
    mimicry samples. ``closed`` = (zero_effort - mimic) / (zero_effort - genuine): 0 means the
    mimics are no closer than a random person, 1 means they are as close as the user.

    Args:
        collected: Output of ``load_npz(COLLECTED_NPZ)``.
        proto: ``splits["collected_protocol"]``.
        stats: Contents of ``norm_stats.json``.

    Returns:
        One row per target and channel plus ``target == "hepsi"`` rows (mean over targets);
        empty if there are no mimicry samples.
    """
    source, subject, rep = collected["source"], collected["subject"], collected["rep"]
    real = source == "collected"
    Z = normalize(collected["X"], stats).astype(np.float64)
    rows = []
    for target in proto["targets"]:
        own = real & (subject == target)
        mimic = (source == "mimic") & (collected["target"] == target)
        enroll = own & _in_range(rep, proto["enroll_reps"])
        if not mimic.any() or not enroll.any():
            continue
        ref = Z[enroll].mean(axis=0)
        groups = {
            "genuine": own & _in_range(rep, proto["genuine_probe_reps"]),
            "zero_effort": real & (subject != target) & _in_range(rep, proto["zero_effort_reps"]),
            "mimic": mimic,
        }
        for c, channel in enumerate(CHANNELS):
            row = {"target": target, "channel": channel, "n_mimic": int(mimic.sum())}
            for name, mask in groups.items():
                row[name] = _channel_distance(Z[mask], ref, c) if mask.any() else np.nan
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    mean = df.groupby("channel", sort=False)[["genuine", "zero_effort", "mimic"]].mean()
    mean = mean.reset_index().assign(target="hepsi", n_mimic=int(df["n_mimic"].sum() / 3))
    df = pd.concat([df, mean[df.columns]], ignore_index=True)
    gap = df["zero_effort"] - df["genuine"]
    df["closed"] = (df["zero_effort"] - df["mimic"]) / gap.where(gap > 0)
    return df


def analyze(
    runs_dir: Path,
    sets: list[TargetSet],
    stats: dict,
    out_dir: Path,
    collected: dict[str, np.ndarray] | None = None,
    collected_proto: dict | None = None,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> list[str]:
    """Builds and writes every A6 analysis table that has data.

    Args:
        runs_dir: ``RESULTS_RUNS``.
        sets: Test target sets (``build_cmu_sets(..., "test", k)``).
        stats: Contents of ``norm_stats.json``.
        out_dir: ``REPORT_TABLES``.
        collected: Collected data, or None.
        collected_proto: ``splits["collected_protocol"]``; needed with ``collected``.
        n_boot: Bootstrap replicates.
        seed: Seed of the resampling.

    Returns:
        Names of the written tables.
    """
    written = []
    scores = load_scores(runs_dir, ROBUSTNESS, "test")
    if scores:
        per_user = per_user_table(scores, user_variability(sets, stats))
        headers = {"target": "Kullanıcı"}
        headers.update({f"eer_{r}": label(r) for r in scores})
        headers.update(
            {
                "intra_std": "Kullanıcı içi std",
                "drift": "Kayıttan kayma",
                "intra_rank": "Değişkenlik sırası",
                "worst": f"En kötü {WORST_N}",
            }
        )
        write_table(per_user, headers, out_dir, "per_user")
        written.append("per_user")

        corr = corr_table(per_user, list(scores))
        headers = {
            "method": "Yöntem",
            "n_users": "Kullanıcı",
            "rho_intra_std": "ρ (iç std)",
            "p_intra_std": "p (iç std)",
            "rho_drift": "ρ (kayma)",
            "p_drift": "p (kayma)",
        }
        write_table(corr, headers, out_dir, "per_user_corr")
        written.append("per_user_corr")

        paired = paired_table(scores, n_boot, seed)
        if not paired.empty:
            headers = {
                "comparison": "Karşılaştırma (A − B)",
                "impostor_label": "Sahte türü",
                "eer_a": "EER A",
                "eer_b": "EER B",
                "diff": "Fark",
                "ci": "%95 GA (bootstrap)",
                "user_diff": "Kullanıcı başına fark (ort.)",
                "wins": "A iyi / B iyi / eşit",
                "wilcoxon_p": "Wilcoxon p",
            }
            write_table(paired, headers, out_dir, "paired")
            written.append("paired")

    if collected is not None and collected_proto is not None:
        mimic = mimic_channel_table(collected, collected_proto, stats)
        if mimic.empty:
            logger.info("No mimicry samples in the collected data; mimic_channels skipped")
        else:
            headers = {
                "target": "Hedef",
                "channel": "Kanal",
                "n_mimic": "Taklit örneği",
                "genuine": "Gerçek",
                "zero_effort": "Zero-effort",
                "mimic": "Taklit",
                "closed": "Kapatılan aralık",
            }
            write_table(mimic, headers, out_dir, "mimic_channels")
            written.append("mimic_channels")
    return written


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    splits = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))
    stats = json.loads(NORM_STATS_FILE.read_text(encoding="utf-8"))
    k = int(load_config(CONFIGS / f"{MAIN_RUN}.yaml")["data"]["k_enroll"])
    sets = build_cmu_sets(load_npz(CMU_NPZ), splits, "test", k)
    collected = load_npz(COLLECTED_NPZ) if COLLECTED_NPZ.exists() else None
    if collected is None:
        logger.info("Missing %s; mimic_channels skipped", COLLECTED_NPZ)
    written = analyze(
        RESULTS_RUNS, sets, stats, REPORT_TABLES, collected, splits["collected_protocol"]
    )
    print(f"Tables written to {REPORT_TABLES}: {', '.join(written) or 'none'}")  # noqa: T201


if __name__ == "__main__":
    main()
