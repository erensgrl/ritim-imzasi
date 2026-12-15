"""Demo model wrapper (B7, contract 5.8). Skeleton: bodies are written by the owner.

The demo app reaches the model only through :class:`DemoModel`.
"""

from pathlib import Path

from src.utils.paths import DEMO_THRESHOLD_FILE, RESULTS_RUNS


class DemoModel:
    """CPU-only wrapper around the frozen ``lstm_best`` model and the demo threshold."""

    def __init__(
        self,
        run_dir: Path = RESULTS_RUNS / "lstm_best",
        threshold_path: Path = DEMO_THRESHOLD_FILE,
    ) -> None:
        """Loads the model and the threshold (CPU only).

        Args:
            run_dir: Run folder of the frozen model.
            threshold_path: ``demo/threshold.json`` written by A6.
        """
        raise NotImplementedError

    def enroll(self, attempts: list[list[dict]]) -> object:
        """Builds a template from 10 browser event lists.

        Args:
            attempts: 10 event lists in the contract 4.5 format.

        Returns:
            Template object.
        """
        raise NotImplementedError

    def verify(self, template: object, events: list[dict]) -> dict:
        """Verifies one attempt.

        Args:
            template: Object returned by :meth:`enroll`.
            events: One event list in the contract 4.5 format.

        Returns:
            {"score": float, "threshold": float, "accept": bool}.
        """
        raise NotImplementedError
