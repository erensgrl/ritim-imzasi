"""Tests for the report scripts (B5): scripts/collect_results.py, scripts/make_figures.py and
src/eval/plots.py. Every test works on fake run folders in ``tmp_path``."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.collect_results import (
    ablation_k_table,
    baselines_table,
    collect,
    grid_table,
    robustness_table,
    to_markdown,
)
from scripts.make_figures import make_figures
from src.eval.plots import METHOD_COLORS, METHOD_ORDER, det_points, label, plot_robustness
from src.utils.paths import CONFIGS


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _metrics(run_id: str, split: str, eer: float, **extra: object) -> dict:
    return {
        "run_id": run_id,
        "split": split,
        "k_enroll": 10,
        "eer": eer,
        "threshold": 0.5,
        "auc": 0.9,
        "eer_per_user_mean": eer - 0.01,
        "eer_per_user_std": 0.05,
        **extra,
    }


def _scores(rng: np.random.Generator, with_attack: bool = True) -> pd.DataFrame:
    sources = {"genuine": 0.7, "zero_effort": 0.3}
    if with_attack:
        sources["forgery_stat"] = 0.5
    frames = [
        pd.DataFrame(
            {
                "target": "s002",
                "probe_source": source,
                "probe_subject": "s002" if source != "zero_effort" else "s003",
                "score": rng.normal(mean, 0.1, 60),
            }
        )
        for source, mean in sources.items()
    ]
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def runs_dir(tmp_path: Path) -> Path:
    """Fake results/runs/ with baselines, one grid run, lstm_best (k 5/10/20) and robustness."""
    runs = tmp_path / "runs"
    rng = np.random.default_rng(0)
    attack = {"attacks": {"forgery_stat": {"asr": 0.6, "eer": 0.35, "n": 60}}}
    for run_id, eer in (("manhattan", 0.11), ("mahalanobis", 0.16), ("lstm_best", 0.14)):
        _write_json(runs / run_id / "metrics_val.json", _metrics(run_id, "val", eer + 0.1))
        _write_json(runs / run_id / "metrics_test.json", _metrics(run_id, "test", eer, **attack))
        _scores(rng).to_csv(runs / run_id / "scores_test.csv", index=False)
    _write_json(
        runs / "manhattan_killourhy" / "metrics_killourhy.json",
        _metrics("manhattan_killourhy", "killourhy", 0.11),
    )
    config = {"run_id": "lstm_best", "data": {"k_enroll": 10}}
    (runs / "lstm_best" / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    for k, eer in ((5, 0.17), (20, 0.12)):
        _write_json(runs / "lstm_best" / f"metrics_val_k{k}.json", _metrics("x", "val", eer))
        _write_json(runs / "lstm_best" / f"metrics_test_k{k}.json", _metrics("x", "test", eer))
    log = pd.DataFrame(
        {
            "epoch": [1, 2, 3, 4],
            "train_loss": [0.5, 0.4, 0.3, 0.25],
            "val_eer": [0.30, 0.20, 0.15, 0.18],
        }
    )
    log.to_csv(runs / "lstm_best" / "train_log.csv", index=False)
    grid_dir = runs / "grid_h32_l1_m05"
    _write_json(grid_dir / "metrics_val.json", _metrics("grid_h32_l1_m05", "val", 0.113))
    log.to_csv(grid_dir / "train_log.csv", index=False)
    return runs


def test_to_markdown_formats_floats_nan_and_bools() -> None:
    df = pd.DataFrame({"name": ["a"], "eer": [0.12345], "auc": [math.nan], "sel": [True]})
    text = to_markdown(df, {"name": "Ad", "eer": "EER", "auc": "AUC", "sel": "Seçilen"})
    lines = text.strip().splitlines()
    assert lines[0] == "| Ad | EER | AUC | Seçilen |"
    assert lines[2] == "| a | 0.123 | — | ✓ |"


def test_baselines_table_skips_missing_runs_and_adds_killourhy(runs_dir: Path) -> None:
    df = baselines_table(runs_dir)
    assert list(df["run_id"]) == ["manhattan", "mahalanobis", "manhattan_killourhy"]
    assert df.loc[0, "test_eer"] == pytest.approx(0.11)
    assert math.isnan(df.loc[2, "val_eer"])


def test_grid_table_reads_config_log_and_marks_selection(runs_dir: Path) -> None:
    df = grid_table(runs_dir, CONFIGS)
    assert list(df["run_id"]) == ["grid_h32_l1_m05"]
    row = df.iloc[0]
    assert (row["hidden"], row["layers"], row["margin"]) == (32, 1, 0.5)
    assert row["best_epoch"] == 3 and row["epochs"] == 4
    assert row["n_params"] > 0
    assert bool(row["selected"])


def test_ablation_k_table_maps_unsuffixed_files_to_config_k(runs_dir: Path) -> None:
    df = ablation_k_table(runs_dir)
    assert list(df["k"]) == [5, 10, 20]
    assert list(df["test_eer"]) == pytest.approx([0.17, 0.14, 0.12])


def test_robustness_table_lists_only_present_attacks(runs_dir: Path) -> None:
    df, attacks = robustness_table(runs_dir)
    assert attacks == ["forgery_stat"]
    assert set(df["run_id"]) == {"manhattan", "mahalanobis", "lstm_best"}
    assert df["forgery_stat_asr"].tolist() == pytest.approx([0.6, 0.6, 0.6])
    assert df["collected_eer"].isna().all()


def test_collect_writes_csv_and_markdown(runs_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "tables"
    written = collect(runs_dir, CONFIGS, out)
    assert written == ["baselines", "grid", "ablation", "ablation_k", "robustness"]
    for name in written:
        assert (out / f"{name}.csv").exists()
        assert (out / f"{name}.md").read_text(encoding="utf-8").startswith("| ")
    assert "İstatistiksel sahte ASR" in (out / "robustness.md").read_text(encoding="utf-8")


def test_collect_on_empty_runs_writes_nothing(tmp_path: Path) -> None:
    out = tmp_path / "tables"
    assert collect(tmp_path / "runs", CONFIGS, out) == []
    assert not out.exists()


def test_make_figures_writes_all_pngs(runs_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "figures"
    written = make_figures(runs_dir, out)
    expected = ["training_curves.png", "det_main.png", "score_hist.png", "robustness.png"]
    assert written == expected
    for name in expected:
        assert (out / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_make_figures_on_empty_runs_writes_nothing(tmp_path: Path) -> None:
    assert make_figures(tmp_path / "runs", tmp_path / "figures") == []


def test_det_points_perfect_separation_reaches_zero_error() -> None:
    far, frr = det_points(np.array([0.9, 0.8]), np.array([0.1, 0.2]))
    assert far.shape == frr.shape
    assert np.any((far == 0.0) & (frr == 0.0))


def test_plot_robustness_without_attacks_raises(tmp_path: Path) -> None:
    empty = pd.DataFrame({"run_id": ["manhattan"], "attack": ["unknown"], "asr": [0.5]})
    with pytest.raises(ValueError):
        plot_robustness(empty, tmp_path / "x.png")


def test_every_method_has_a_unique_color_and_label() -> None:
    assert set(METHOD_ORDER) == set(METHOD_COLORS)
    assert len(set(METHOD_COLORS.values())) == len(METHOD_COLORS)
    assert all(label(run_id) != run_id for run_id in METHOD_ORDER)
    assert label("unknown_run") == "unknown_run"
