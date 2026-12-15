"""Build the report tables from ``results/runs/`` (B5, contract 7.3).

Writes ``report/tables/{baselines,grid,ablation,ablation_k,robustness}.{csv,md}``. Every number
is read from a run folder's ``metrics_*.json`` or ``train_log.csv``; nothing is typed by hand.
Runs that are missing are skipped with a log line, so the script also works on partial results.

Usage (from the repository root)::

    python -m scripts.collect_results
"""

import json
import logging
import math
from pathlib import Path

import pandas as pd
import yaml

from scripts.freeze_best import count_parameters
from src.eval.plots import label
from src.utils.config import load_config
from src.utils.paths import CONFIGS, REPORT_TABLES, RESULTS_RUNS

logger = logging.getLogger(__name__)

BASELINES: tuple[str, ...] = ("manhattan", "mahalanobis", "ocsvm")
KILLOURHY_RUN: str = "manhattan_killourhy"
ABLATIONS: dict[str, str] = {
    "lstm_best": "Seçilen model (LSTM, triplet_all)",
    "abl_gru": "Kodlayıcı: GRU",
    "abl_mlp": "Kodlayıcı: MLP",
    "abl_contrastive": "Kayıp: contrastive",
    "abl_triplet_hard": "Kayıp: batch-hard triplet",
}
K_RUNS: tuple[str, ...] = ("lstm_best", "manhattan")
K_VALUES: tuple[int, ...] = (5, 10, 20)
ROBUSTNESS: tuple[str, ...] = (
    "manhattan",
    "mahalanobis",
    "ocsvm",
    "abl_mlp",
    "abl_gru",
    "lstm_best",
    "lstm_defense",
)
ATTACKS: tuple[str, ...] = ("forgery_stat", "forgery_gan", "mimic")


def read_metrics(runs_dir: Path, run_id: str, name: str) -> dict | None:
    """Reads ``runs_dir/run_id/name`` (a metrics JSON), or returns None if it is missing."""
    path = runs_dir / run_id / name
    if not path.exists():
        logger.info("Missing %s; skipped", path)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_config_dict(path: Path) -> dict:
    """Reads a run folder's ``config.yaml`` without the file-name check of ``load_config``."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _get(metrics: dict | None, key: str) -> float:
    return float(metrics[key]) if metrics and key in metrics else math.nan


def to_markdown(df: pd.DataFrame, headers: dict[str, str]) -> str:
    """Formats a table as GitHub Markdown; floats with 3 decimals, NaN as an em dash.

    Args:
        df: Table with the columns of ``headers``.
        headers: ``column -> Turkish header``, in display order.

    Returns:
        Markdown text ending with a newline.
    """

    def cell(value: object) -> str:
        if isinstance(value, float):
            return "—" if math.isnan(value) else f"{value:.3f}"
        if isinstance(value, bool):
            return "✓" if value else ""
        return str(value)

    cols = list(headers)
    lines = [
        "| " + " | ".join(headers[c] for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df[cols].iterrows():
        lines.append("| " + " | ".join(cell(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def write_table(df: pd.DataFrame, headers: dict[str, str], out_dir: Path, name: str) -> None:
    """Writes ``<name>.csv`` (all columns, raw values) and ``<name>.md`` (``headers`` only)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    (out_dir / f"{name}.md").write_text(to_markdown(df, headers), encoding="utf-8")
    logger.info("Wrote %s.{csv,md} (%d rows)", out_dir / name, len(df))


def baselines_table(runs_dir: Path) -> pd.DataFrame:
    """Baselines on val and test (our protocol) plus the Killourhy sanity check."""
    rows = []
    for run_id in BASELINES:
        val = read_metrics(runs_dir, run_id, "metrics_val.json")
        test = read_metrics(runs_dir, run_id, "metrics_test.json")
        if val is None and test is None:
            continue
        rows.append(
            {
                "run_id": run_id,
                "method": label(run_id),
                "protocol": "Bizim protokol (k = 10)",
                "val_eer": _get(val, "eer"),
                "test_eer": _get(test, "eer"),
                "test_eer_user_mean": _get(test, "eer_per_user_mean"),
                "test_eer_user_std": _get(test, "eer_per_user_std"),
                "test_auc": _get(test, "auc"),
            }
        )
    kh = read_metrics(runs_dir, KILLOURHY_RUN, "metrics_killourhy.json")
    if kh is not None:
        rows.append(
            {
                "run_id": KILLOURHY_RUN,
                "method": label("manhattan"),
                "protocol": "Killourhy (51 kullanıcı, kayıt 200)",
                "val_eer": math.nan,
                "test_eer": _get(kh, "eer"),
                "test_eer_user_mean": _get(kh, "eer_per_user_mean"),
                "test_eer_user_std": _get(kh, "eer_per_user_std"),
                "test_auc": _get(kh, "auc"),
            }
        )
    return pd.DataFrame(rows)


def grid_table(runs_dir: Path, configs_dir: Path) -> pd.DataFrame:
    """Grid runs sorted by val EER, with the frozen selection marked."""
    best = configs_dir / "lstm_best.yaml"
    selected = load_config(best).get("selected_from") if best.exists() else None
    rows = []
    for path in sorted((configs_dir / "grid").glob("grid_*.yaml")):
        cfg = load_config(path)
        val = read_metrics(runs_dir, cfg["run_id"], "metrics_val.json")
        log_path = runs_dir / cfg["run_id"] / "train_log.csv"
        if val is None or not log_path.exists():
            continue
        log = pd.read_csv(log_path)
        rows.append(
            {
                "run_id": cfg["run_id"],
                "hidden": cfg["model"]["hidden"],
                "layers": cfg["model"]["layers"],
                "margin": float(cfg["loss"]["margin"]),
                "n_params": count_parameters(cfg["model"]),
                "val_eer": _get(val, "eer"),
                "best_epoch": int(log.loc[log["val_eer"].idxmin(), "epoch"]),
                "epochs": int(log["epoch"].max()),
                "selected": cfg["run_id"] == selected,
            }
        )
    df = pd.DataFrame(rows)
    return df.sort_values(["val_eer", "n_params"]).reset_index(drop=True) if rows else df


def ablation_table(runs_dir: Path) -> pd.DataFrame:
    """The selected model and its one-change ablations, val and test."""
    rows = []
    for run_id, change in ABLATIONS.items():
        val = read_metrics(runs_dir, run_id, "metrics_val.json")
        test = read_metrics(runs_dir, run_id, "metrics_test.json")
        if val is None and test is None:
            continue
        rows.append(
            {
                "run_id": run_id,
                "change": change,
                "val_eer": _get(val, "eer"),
                "test_eer": _get(test, "eer"),
                "test_eer_user_mean": _get(test, "eer_per_user_mean"),
                "test_auc": _get(test, "auc"),
            }
        )
    return pd.DataFrame(rows)


def ablation_k_table(runs_dir: Path) -> pd.DataFrame:
    """Enrollment size k (contract 9.3): files without suffix belong to the config's k."""
    rows = []
    for run_id in K_RUNS:
        cfg_path = runs_dir / run_id / "config.yaml"
        if not cfg_path.exists():
            continue
        k_cfg = int(load_config_dict(cfg_path)["data"]["k_enroll"])
        for k in K_VALUES:
            suffix = "" if k == k_cfg else f"_k{k}"
            val = read_metrics(runs_dir, run_id, f"metrics_val{suffix}.json")
            test = read_metrics(runs_dir, run_id, f"metrics_test{suffix}.json")
            if val is None and test is None:
                continue
            rows.append(
                {
                    "run_id": run_id,
                    "method": label(run_id),
                    "k": k,
                    "val_eer": _get(val, "eer"),
                    "test_eer": _get(test, "eer"),
                }
            )
    return pd.DataFrame(rows)


def robustness_table(runs_dir: Path, split: str = "test") -> tuple[pd.DataFrame, list[str]]:
    """A6 matrix: zero-effort EER and, per attack, ASR and EER (genuine vs attack).

    Args:
        runs_dir: ``RESULTS_RUNS``.
        split: ``"test"`` (report) or ``"val"``.

    Returns:
        (table, attacks present in at least one row). Attack columns are ``<attack>_asr`` and
        ``<attack>_eer``; ``collected_eer`` holds the EER on the collected data when present.
    """
    rows, present = [], set()
    for run_id in ROBUSTNESS:
        metrics = read_metrics(runs_dir, run_id, f"metrics_{split}.json")
        if metrics is None:
            continue
        collected = read_metrics(runs_dir, run_id, "metrics_collected.json")
        row = {
            "run_id": run_id,
            "method": label(run_id),
            "zero_effort_eer": _get(metrics, "eer"),
            "collected_eer": _get(collected, "eer"),
        }
        merged = {**metrics.get("attacks", {}), **(collected or {}).get("attacks", {})}
        for attack in ATTACKS:
            if attack in merged:
                present.add(attack)
            row[f"{attack}_asr"] = float(merged[attack]["asr"]) if attack in merged else math.nan
            row[f"{attack}_eer"] = float(merged[attack]["eer"]) if attack in merged else math.nan
        rows.append(row)
    attacks = [a for a in ATTACKS if a in present]
    return pd.DataFrame(rows), attacks


ATTACK_HEADERS: dict[str, str] = {
    "forgery_stat": "İstatistiksel sahte",
    "forgery_gan": "GAN sahte",
    "mimic": "İnsan taklidi",
}


def collect(runs_dir: Path, configs_dir: Path, out_dir: Path) -> list[str]:
    """Builds and writes every table that has data.

    Returns:
        Names of the written tables.
    """
    written = []

    df = baselines_table(runs_dir)
    if not df.empty:
        headers = {
            "method": "Yöntem",
            "protocol": "Protokol",
            "val_eer": "Val EER",
            "test_eer": "Test EER",
            "test_eer_user_mean": "Kullanıcı başına EER (ort.)",
            "test_eer_user_std": "Kullanıcı başına EER (std)",
            "test_auc": "Test AUC",
        }
        write_table(df, headers, out_dir, "baselines")
        written.append("baselines")

    df = grid_table(runs_dir, configs_dir)
    if not df.empty:
        headers = {
            "run_id": "Koşu",
            "hidden": "Gizli boyut",
            "layers": "Katman",
            "margin": "Margin",
            "n_params": "Parametre",
            "val_eer": "Val EER",
            "best_epoch": "En iyi epoch",
            "epochs": "Epoch",
            "selected": "Seçilen",
        }
        write_table(df, headers, out_dir, "grid")
        written.append("grid")

    df = ablation_table(runs_dir)
    if not df.empty:
        headers = {
            "change": "Değişiklik",
            "val_eer": "Val EER",
            "test_eer": "Test EER",
            "test_eer_user_mean": "Kullanıcı başına EER (test)",
            "test_auc": "Test AUC",
        }
        write_table(df, headers, out_dir, "ablation")
        written.append("ablation")

    df = ablation_k_table(runs_dir)
    if not df.empty:
        headers = {"method": "Yöntem", "k": "k", "val_eer": "Val EER", "test_eer": "Test EER"}
        write_table(df, headers, out_dir, "ablation_k")
        written.append("ablation_k")

    df, attacks = robustness_table(runs_dir)
    if not df.empty:
        headers = {"method": "Yöntem", "zero_effort_eer": "Zero-effort EER"}
        for attack in attacks:
            headers[f"{attack}_asr"] = f"{ATTACK_HEADERS[attack]} ASR"
            headers[f"{attack}_eer"] = f"{ATTACK_HEADERS[attack]} EER"
        if df["collected_eer"].notna().any():
            headers["collected_eer"] = "Toplanan veride EER"
        write_table(df, headers, out_dir, "robustness")
        written.append("robustness")
    return written


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    written = collect(RESULTS_RUNS, CONFIGS, REPORT_TABLES)
    print(f"Tables written to {REPORT_TABLES}: {', '.join(written) or 'none'}")  # noqa: T201


if __name__ == "__main__":
    main()
