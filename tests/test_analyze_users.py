"""Tests for the A6 analysis scripts: scripts/analyze_users.py and scripts/make_demo_threshold.py.

Everything runs on small fake arrays and fake run folders in ``tmp_path``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.analyze_users import (
    WORST_N,
    analyze,
    corr_table,
    mimic_channel_table,
    paired_bootstrap,
    paired_table,
    per_user_table,
    user_eers,
    user_variability,
)
from scripts.make_demo_threshold import demo_threshold, write_demo_threshold
from src.eval.protocol import TargetSet

STATS: dict = {"mean": np.zeros((11, 3)).tolist(), "std": np.ones((11, 3)).tolist(), "clip": 5.0}
PROTO: dict = {
    "targets": ["u01", "u02"],
    "enroll_reps": [1, 10],
    "leaked_reps": [11, 20],
    "genuine_probe_reps": [21, 30],
    "zero_effort_reps": [1, 5],
}


def _scores(rng: np.random.Generator, gaps: dict[str, float], n: int = 40) -> pd.DataFrame:
    """Fake scores_test.csv: per target, genuine ~ N(gap, 1) and impostors ~ N(0, 1)."""
    frames = []
    for target, gap in gaps.items():
        for source, mean in (("genuine", gap), ("zero_effort", 0.0), ("forgery_stat", gap / 2)):
            frames.append(
                pd.DataFrame(
                    {
                        "target": target,
                        "probe_source": source,
                        "probe_subject": target,
                        "score": rng.normal(mean, 1.0, n),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def _sets(rng: np.random.Generator, spreads: dict[str, float]) -> list[TargetSet]:
    sets = []
    for target, spread in spreads.items():
        genuine = rng.normal(0.0, spread, (30, 11, 3)).astype(np.float32)
        enroll = rng.normal(0.0, spread, (10, 11, 3)).astype(np.float32)
        subjects = np.full(30, target)
        sets.append(TargetSet(target, enroll, {"genuine": (genuine, subjects)}))
    return sets


GAPS: dict[str, float] = {"s1": 3.0, "s2": 2.0, "s3": 1.0, "s4": 0.5}


def test_user_eers_orders_users_by_separation() -> None:
    eers = user_eers(_scores(np.random.default_rng(0), GAPS, n=200))
    assert list(eers.index) == ["s1", "s2", "s3", "s4"]
    assert eers.is_monotonic_increasing


def test_user_variability_grows_with_spread() -> None:
    var = user_variability(_sets(np.random.default_rng(0), {"a": 0.1, "b": 1.0}), STATS)
    assert list(var.columns) == ["target", "intra_std", "drift"]
    assert var.loc[0, "intra_std"] < var.loc[1, "intra_std"]
    assert (var["drift"] >= 0).all()


def test_per_user_table_marks_worst_users_of_main_run() -> None:
    rng = np.random.default_rng(1)
    scores = {"lstm_best": _scores(rng, GAPS, n=200), "manhattan": _scores(rng, GAPS)}
    spreads = {"s1": 0.2, "s2": 0.4, "s3": 0.6, "s4": 0.8}
    table = per_user_table(scores, user_variability(_sets(rng, spreads), STATS))
    assert list(table["target"][:WORST_N]) == ["s4", "s3", "s2"]
    assert table["worst"].sum() == WORST_N
    assert {"eer_lstm_best", "eer_manhattan", "intra_rank"} <= set(table.columns)
    assert table.loc[table["target"] == "s4", "intra_rank"].item() == 1


def test_corr_table_reports_spearman_per_method() -> None:
    per_user = pd.DataFrame(
        {"eer_m": [0.1, 0.2, 0.3, 0.4], "intra_std": [1.0, 2.0, 3.0, 4.0], "drift": [4, 3, 2, 1]}
    )
    corr = corr_table(per_user, ["m"])
    assert corr.loc[0, "rho_intra_std"] == pytest.approx(1.0)
    assert corr.loc[0, "rho_drift"] == pytest.approx(-1.0)


def test_paired_bootstrap_identical_methods_give_zero_difference() -> None:
    scores = _scores(np.random.default_rng(2), GAPS)
    result = paired_bootstrap(scores, scores, "zero_effort", n_boot=50)
    assert result["diff"] == 0.0
    assert result["ci_low"] == result["ci_high"] == 0.0
    assert result["ties"] == len(GAPS)
    assert result["wilcoxon_p"] == 1.0


def test_paired_bootstrap_better_method_has_negative_ci() -> None:
    rng = np.random.default_rng(3)
    users = {f"s{i}": 1.0 for i in range(8)}
    better = _scores(rng, {u: 4.0 for u in users}, n=100)
    worse = _scores(rng, users, n=100)
    result = paired_bootstrap(better, worse, "zero_effort", n_boot=200)
    assert result["diff"] < 0 and result["ci_high"] < 0
    assert result["a_better"] == len(users)


def test_paired_bootstrap_needs_common_targets() -> None:
    rng = np.random.default_rng(4)
    with pytest.raises(ValueError):
        paired_bootstrap(_scores(rng, {"s1": 1.0}), _scores(rng, {"s2": 1.0}), "zero_effort")


def test_paired_table_skips_pairs_without_scores() -> None:
    rng = np.random.default_rng(5)
    scores = {"lstm_defense": _scores(rng, GAPS), "lstm_best": _scores(rng, GAPS)}
    table = paired_table(scores, n_boot=20)
    assert set(table["method_b"]) == {"lstm_best"}
    assert set(table["impostor"]) == {"zero_effort", "forgery_stat"}


def _collected(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Two targets and one volunteer; mimics copy the target's H but not DD/UD."""
    profiles = {"u01": 1.0, "u02": -1.0, "v01": 0.0}
    rows: list[tuple[np.ndarray, str, int, str, str]] = []
    for user, level in profiles.items():
        for r in range(1, 31):
            sample = np.full((11, 3), level) + rng.normal(0, 0.1, (11, 3))
            rows.append((sample, user, r, "collected", user))
    for user in ("u01", "u02"):
        for r in range(1, 11):
            sample = np.full((11, 3), 3.0) + rng.normal(0, 0.1, (11, 3))
            sample[:, 0] = profiles[user] + rng.normal(0, 0.1, 11)
            rows.append((sample, "v01", r, "mimic", user))
    X, subject, rep, source, target = zip(*rows, strict=True)
    return {
        "X": np.asarray(X, dtype=np.float32),
        "subject": np.asarray(subject),
        "rep": np.asarray(rep, dtype=np.int16),
        "source": np.asarray(source),
        "target": np.asarray(target),
    }


def test_mimic_channel_table_finds_the_copied_channel() -> None:
    table = mimic_channel_table(_collected(np.random.default_rng(6)), PROTO, STATS)
    every = table[table["target"] == "hepsi"].set_index("channel")
    assert list(every.index) == ["H", "DD", "UD"]
    assert every.loc["H", "closed"] > 0.8
    assert every.loc["DD", "closed"] < 0 and every.loc["UD", "closed"] < 0
    assert len(table) == 3 * (len(PROTO["targets"]) + 1)


def test_mimic_channel_table_without_mimics_is_empty() -> None:
    data = _collected(np.random.default_rng(7))
    keep = data["source"] == "collected"
    real_only = {key: arr[keep] for key, arr in data.items()}
    assert mimic_channel_table(real_only, PROTO, STATS).empty


def test_analyze_writes_tables(tmp_path: Path) -> None:
    rng = np.random.default_rng(8)
    runs = tmp_path / "runs"
    for run_id in ("manhattan", "lstm_best", "lstm_defense"):
        (runs / run_id).mkdir(parents=True)
        _scores(rng, GAPS).to_csv(runs / run_id / "scores_test.csv", index=False)
    sets = _sets(rng, {"s1": 0.2, "s2": 0.4, "s3": 0.6, "s4": 0.8})
    out = tmp_path / "tables"
    written = analyze(runs, sets, STATS, out, _collected(rng), PROTO, n_boot=20)
    assert written == ["per_user", "per_user_corr", "paired", "mimic_channels"]
    for name in written:
        assert (out / f"{name}.csv").exists() and (out / f"{name}.md").exists()


def test_analyze_without_runs_writes_nothing(tmp_path: Path) -> None:
    assert analyze(tmp_path / "runs", [], STATS, tmp_path / "tables") == []


def test_demo_threshold_separates_scores() -> None:
    scores = pd.DataFrame(
        {
            "probe_source": ["genuine"] * 3 + ["zero_effort"] * 3 + ["mimic"],
            "score": [0.9, 0.8, 0.7, 0.3, 0.2, 0.1, 0.95],
        }
    )
    eer, threshold = demo_threshold(scores)
    assert eer == 0.0
    assert 0.3 <= threshold <= 0.7


def test_write_demo_threshold_follows_schema(tmp_path: Path) -> None:
    run_dir = tmp_path / "lstm_best"
    run_dir.mkdir()
    scores = pd.DataFrame(
        {"probe_source": ["genuine", "genuine", "zero_effort"], "score": [0.9, 0.8, 0.1]}
    )
    scores.to_csv(run_dir / "scores_collected.csv", index=False)
    out = tmp_path / "demo" / "threshold.json"
    write_demo_threshold(run_dir, out)
    record = json.loads(out.read_text(encoding="utf-8"))
    assert set(record) == {"threshold", "run_id", "source", "created"}
    assert record["run_id"] == "lstm_best" and record["source"] == "collected"


def test_write_demo_threshold_without_scores_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        write_demo_threshold(tmp_path / "lstm_best", tmp_path / "threshold.json")