"""Browser keydown/keyup events -> standard sequence. Owner: C1 (Eren). Contract section 5.7.

Used by the collector, the demo and DemoModel.
"""

import numpy as np

# Compared with event key.lower(), except "Enter". Shift events are ignored.
EXPECTED_KEYS = [".", "t", "i", "e", "5", "r", "o", "a", "n", "l", "Enter"]


def events_to_sequence(events: list[dict]) -> np.ndarray:
    """Converts recorded browser events of one attempt to a sequence.

    Args:
        events: [{"key": str, "code": str, "type": "down" | "up", "t_ms": float}, ...]

    Returns:
        (11, 3) float32 raw sequence, seconds, channels [H, DD, UD].

    Raises:
        ValueError: On a wrong key, Backspace, a missing down/up event, or a key count != 11.
    """
    raise NotImplementedError("C1")
