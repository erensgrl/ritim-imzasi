"""Browser event -> standard sequence converter (C1, contract 5.7).

Converts the raw keydown/keyup events of one attempt (contract 4.5) into the standard
(11, 3) sequence of contract 4.1. ``EXPECTED_KEYS`` is a shared constant fixed by the repo
skeleton; do not change it.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)

# Compared with key.lower(), except "Enter".
EXPECTED_KEYS: list[str] = [".", "t", "i", "e", "5", "r", "o", "a", "n", "l", "Enter"]

# Modifier keys that produce no character; CapsLock may be used instead of Shift for "R".
_IGNORED_KEYS: frozenset[str] = frozenset({"shift", "capslock"})
_REJECTED_KEYS: frozenset[str] = frozenset({"backspace"})
_VALID_TYPES: frozenset[str] = frozenset({"down", "up"})


def _normalize_key(key: str) -> str:
    """Maps a browser ``event.key`` to the spelling of ``EXPECTED_KEYS``.

    The Turkish keyboard gives the dotted capital ``"İ"`` for the ``i`` key while CapsLock is
    on; ``"İ".lower()`` is two code points, so it is mapped to ``"i"`` explicitly.

    Args:
        key: Raw ``event.key``, e.g. ``"R"``, ``"r"``, ``"İ"`` or ``"Enter"``.

    Returns:
        The lower-cased key, except ``"Enter"``, which keeps its capital letter.
    """
    if key == "İ":  # "İ", LATIN CAPITAL LETTER I WITH DOT ABOVE
        return "i"
    lowered = key.lower()
    return "Enter" if lowered == "enter" else lowered


def events_to_sequence(events: list[dict]) -> np.ndarray:
    """Browser keydown/keyup events -> (11, 3) float32 raw, seconds.

    Shift and CapsLock events are ignored, so the capital "R" may be typed either way.

    Events are processed in time order and every down/up pair is matched by key name (the
    password has no repeated character). Rollover, i.e. pressing the next key before
    releasing the previous one, is allowed and gives a negative UD. A second keydown of a
    key that is still held is the browser's auto-repeat and is ignored.

    Args:
        events: Dicts with ``key``, ``code``, ``type`` (``"down"`` | ``"up"``) and ``t_ms``
            (milliseconds since the first event), as in contract 4.5.

    Returns:
        (11, 3) float32, seconds, raw; channels H, DD, UD. Row t = 0 has DD = UD = 0 and
        UD(t) = DD(t) - H(t-1) for t = 1..10.

    Raises:
        ValueError: On a wrong key, Backspace, a missing down/up or a different key count.
    """
    downs: dict[str, float] = {}
    ups: dict[str, float] = {}
    down_order: list[str] = []

    try:
        ordered = sorted(events, key=lambda e: float(e["t_ms"]))  # stable for equal times
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Every event needs a numeric 't_ms'.") from exc

    for event in ordered:
        try:
            raw_key = str(event["key"])
            kind = str(event["type"])
            t_s = float(event["t_ms"]) / 1000.0
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Malformed event: {event!r}") from exc

        lowered = raw_key.lower()
        if lowered in _IGNORED_KEYS:
            continue
        if lowered in _REJECTED_KEYS:
            raise ValueError("Backspace pressed; the attempt must be typed again.")
        if kind not in _VALID_TYPES:
            raise ValueError(f"Unknown event type {kind!r}.")

        key = _normalize_key(raw_key)
        if key not in EXPECTED_KEYS:
            raise ValueError(f"Wrong key {raw_key!r}.")

        if kind == "down":
            if key in downs:
                if key not in ups:
                    logger.debug("Auto-repeat of %r ignored", raw_key)
                    continue
                raise ValueError(f"Key {raw_key!r} pressed more than once.")
            downs[key] = t_s
            down_order.append(key)
        else:
            if key not in downs:
                raise ValueError(f"Key {raw_key!r} released without a press (missing down).")
            if key in ups:
                raise ValueError(f"Key {raw_key!r} released more than once.")
            ups[key] = t_s

    if len(down_order) != len(EXPECTED_KEYS):
        raise ValueError(
            f"Expected {len(EXPECTED_KEYS)} keys, got {len(down_order)}: {down_order}."
        )
    if down_order != EXPECTED_KEYS:
        raise ValueError(f"Wrong key order: {down_order}.")
    missing_up = [k for k in EXPECTED_KEYS if k not in ups]
    if missing_up:
        raise ValueError(f"Missing up event for keys: {missing_up}.")

    down_t = np.array([downs[k] for k in EXPECTED_KEYS], dtype=np.float64)
    up_t = np.array([ups[k] for k in EXPECTED_KEYS], dtype=np.float64)

    seq = np.zeros((len(EXPECTED_KEYS), 3), dtype=np.float64)
    seq[:, 0] = up_t - down_t  # H
    seq[1:, 1] = down_t[1:] - down_t[:-1]  # DD
    seq[1:, 2] = down_t[1:] - up_t[:-1]  # UD, negative on rollover
    return seq.astype(np.float32)
