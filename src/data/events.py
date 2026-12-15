"""Browser event -> standard sequence converter (C1, contract 5.7). Skeleton.

``EXPECTED_KEYS`` is a shared constant fixed by the repo skeleton; do not change it.
"""

import numpy as np

# Compared with key.lower(), except "Enter".
EXPECTED_KEYS: list[str] = [".", "t", "i", "e", "5", "r", "o", "a", "n", "l", "Enter"]


def events_to_sequence(events: list[dict]) -> np.ndarray:
    """Browser keydown/keyup events -> (11, 3) float32 raw, seconds. Shift events are ignored.

    Args:
        events: Dicts with ``key``, ``code``, ``type`` ('down' | 'up') and ``t_ms``
            (milliseconds since the first event), as in contract 4.5.

    Returns:
        (11, 3) float32, seconds, raw; channels H, DD, UD.

    Raises:
        ValueError: On a wrong key, Backspace, a missing down/up or a different key count.
    """
    raise NotImplementedError
