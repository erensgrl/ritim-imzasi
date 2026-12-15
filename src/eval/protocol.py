"""Evaluation protocol (A3, contract 5.5 and 9). Skeleton: body comes in A3."""

from pathlib import Path

from src.eval.verifier import Verifier


def evaluate(
    verifier: Verifier,
    split: str,
    cfg: dict,
    run_dir: Path,
    k: int | None = None,
) -> dict:
    """Evaluates a verifier and writes scores and metrics to ``run_dir``.

    Writes ``scores_<split>.csv`` and ``metrics_<split>.json``; with ``k`` given, the files are
    ``scores_<split>_k<k>.csv`` and ``metrics_<split>_k<k>.json`` (contract 9.3).

    Args:
        verifier: Verifier under test.
        split: One of 'val', 'test', 'collected'.
        cfg: Validated config.
        run_dir: Run folder, ``RESULTS_RUNS / cfg["run_id"]``.
        k: Enrollment samples override (max 50; max 10 on collected data).

    Returns:
        The metrics dict (contract 7.2).
    """
    raise NotImplementedError
