"""Model access for the demo. Owner: B7 (Ayberk). Contract section 5.8.

The demo app talks to the model only through DemoModel. CPU only.
"""

from typing import Any


class DemoModel:
    def __init__(
        self,
        run_dir: str = "results/runs/lstm_best",
        threshold_path: str = "demo/threshold.json",
    ) -> None:
        raise NotImplementedError("B7")

    def enroll(self, attempts: list[list[dict]]) -> Any:
        """10 event lists (see src.data.events) -> template."""
        raise NotImplementedError("B7")

    def verify(self, template: Any, events: list[dict]) -> dict:
        """One event list -> {"score": float, "threshold": float, "accept": bool}."""
        raise NotImplementedError("B7")
