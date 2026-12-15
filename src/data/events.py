"""Convert raw browser keystroke events into the standard (11, 3) sequence.

See the technical contract, sections 4.1 (standard sequence), 4.5 (raw JSON) and 5.7.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

EXPECTED_KEYS = [
    ".",
    "t",
    "i",
    "e",
    "5",
    "r",
    "o",
    "a",
    "n",
    "l",
    "Enter",
]  # compared with key.lower(), except Enter

_IGNORED_KEYS = {"shift"}
_REJECTED_KEYS = {"backspace"}
_VALID_TYPES = {"down", "up"}


def _normalize_key(key: str) -> str:
    """Maps a browser `event.key` to the spelling used in EXPECTED_KEYS.

    Args:
        key: Raw `event.key` value, e.g. "R", "r", "Enter".

    Returns:
        Lower-cased key, except "Enter" which keeps its capitalisation.
    """
    lowered = key.lower()
    return "Enter" if lowered == "enter" else lowered


def events_to_sequence(events: list[dict]) -> np.ndarray:
    """Browser keydown/keyup events -> (11, 3) float32 raw, seconds. Shift events are ignored.

    Each event is a dict with at least ``key`` (str), ``type`` ("down" | "up") and
    ``t_ms`` (float, milliseconds). The password has no repeated characters, so every
    down/up pair is matched by key name. Rollover (pressing the next key before releasing
    the previous one) is allowed and yields a negative UD.

    Args:
        events: Raw events of one attempt, as recorded by the browser (contract 4.5).

    Returns:
        X: (11, 3) float32, seconds, raw (not normalized). Columns are H, DD, UD.
            Row t=0 has DD = UD = 0 and UD(t) = DD(t) - H(t-1) for t = 1..10.

    Raises:
        ValueError: on wrong key, Backspace, missing down/up, or a different key count.
    """
    downs: dict[str, float] = {}
    ups: dict[str, float] = {}
    down_order: list[str] = []

    ordered = sorted(events, key=lambda e: float(e["t_ms"]))  # stable: keeps ties in input order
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
            raise ValueError("Backspace pressed; attempt must be retyped.")
        if kind not in _VALID_TYPES:
            raise ValueError(f"Unknown event type {kind!r}.")

        key = _normalize_key(raw_key)
        if key not in EXPECTED_KEYS:
            raise ValueError(f"Wrong key {raw_key!r}.")

        if kind == "down":
            if key in downs:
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
    seq[1:, 2] = down_t[1:] - up_t[:-1]  # UD, may be negative
    logger.debug("Converted %d events into a sequence.", len(events))
    return seq.astype(np.float32)
