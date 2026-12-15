"""Demo model wrapper (B7, contract 5.8).

The demo app reaches the model only through :class:`DemoModel`. It loads the frozen
``lstm_best`` encoder on the CPU and the demo threshold from ``demo/threshold.json``
(contract 7.2; since v1.4 the threshold is ``lstm_best``'s validation τ, contract 9.17).
"""

import json
import logging
from pathlib import Path

import numpy as np

from src.data.events import events_to_sequence
from src.models.siamese import SiameseVerifier
from src.utils.paths import DEMO_THRESHOLD_FILE, RESULTS_RUNS

logger = logging.getLogger(__name__)

ENROLL_ATTEMPTS: int = 10  # contract 5.8: 10 event lists -> template


class DemoModel:
    """CPU-only wrapper around the frozen ``lstm_best`` model and the demo threshold.

    Attributes:
        verifier: The loaded Siamese verifier (CPU).
        threshold: Demo threshold τ; accept if ``score >= threshold``.
        threshold_info: Full contents of ``threshold.json``.
    """

    def __init__(
        self,
        run_dir: Path = RESULTS_RUNS / "lstm_best",
        threshold_path: Path = DEMO_THRESHOLD_FILE,
    ) -> None:
        """Loads the model and the threshold (CPU only).

        Args:
            run_dir: Run folder of the frozen model.
            threshold_path: ``demo/threshold.json`` written by A6.

        Raises:
            FileNotFoundError: If ``model.pt`` or ``threshold.json`` is missing.
        """
        run_dir = Path(run_dir)
        threshold_path = Path(threshold_path)
        if not (run_dir / "model.pt").exists():
            raise FileNotFoundError(f"{run_dir / 'model.pt'} not found")
        if not threshold_path.exists():
            raise FileNotFoundError(
                f"{threshold_path} not found; run 'python -m scripts.make_demo_threshold'"
            )
        self.verifier = SiameseVerifier.load(run_dir)
        self.threshold_info: dict = json.loads(threshold_path.read_text(encoding="utf-8"))
        self.threshold = float(self.threshold_info["threshold"])
        if self.threshold_info.get("run_id") != run_dir.name:
            logger.warning(
                "threshold.json belongs to run %r, model is %r",
                self.threshold_info.get("run_id"),
                run_dir.name,
            )
        logger.info(
            "DemoModel: %s, threshold %.4f (%s)",
            run_dir.name,
            self.threshold,
            self.threshold_info.get("source"),
        )

    def enroll(self, attempts: list[list[dict]]) -> object:
        """Builds a template from 10 browser event lists.

        Args:
            attempts: 10 event lists in the contract 4.5 format.

        Returns:
            Template object (L2-normalized mean embedding).

        Raises:
            ValueError: If there are not exactly 10 attempts or an attempt is invalid
                (see ``events_to_sequence``).
        """
        if len(attempts) != ENROLL_ATTEMPTS:
            raise ValueError(f"Expected {ENROLL_ATTEMPTS} attempts, got {len(attempts)}")
        X = np.stack([events_to_sequence(events) for events in attempts])
        return self.verifier.enroll(X)

    def verify(self, template: object, events: list[dict]) -> dict:
        """Verifies one attempt.

        Args:
            template: Object returned by :meth:`enroll`.
            events: One event list in the contract 4.5 format.

        Returns:
            {"score": float, "threshold": float, "accept": bool}.

        Raises:
            ValueError: If the attempt is invalid (see ``events_to_sequence``).
        """
        x = events_to_sequence(events)[np.newaxis]
        score = float(self.verifier.score(template, x)[0])
        return {"score": score, "threshold": self.threshold, "accept": score >= self.threshold}
