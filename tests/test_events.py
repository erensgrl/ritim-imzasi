"""Tests for src.data.events.events_to_sequence (contract 4.1, 5.7, 8)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.events import EXPECTED_KEYS, events_to_sequence

# CMU column names per row t (contract 4.1 table): (H, DD, UD); row 0 has no DD/UD.
_CMU_NAMES = ["period", "t", "i", "e", "five", "Shift.r", "o", "a", "n", "l", "Return"]
_BROWSER = [
    (".", "Period"),
    ("t", "KeyT"),
    ("i", "KeyI"),
    ("e", "KeyE"),
    ("5", "Digit5"),
    ("R", "KeyR"),
    ("o", "KeyO"),
    ("a", "KeyA"),
    ("n", "KeyN"),
    ("l", "KeyL"),
    ("Enter", "Enter"),
]


def _make_row(h: list[float], dd: list[float]) -> pd.Series:
    """Builds a CMU-like row with 31 timing columns; UD derived as DD(t) - H(t-1)."""
    row: dict[str, float] = {"H.period": h[0]}
    for t in range(1, 11):
        prev, cur = _CMU_NAMES[t - 1], _CMU_NAMES[t]
        row[f"DD.{prev}.{cur}"] = dd[t]
        row[f"UD.{prev}.{cur}"] = dd[t] - h[t - 1]
        row[f"H.{cur}"] = h[t]
    return pd.Series(row)


def _reference_sequence(row: pd.Series) -> np.ndarray:
    """Local stand-in for B1's to_sequence(row), built from the contract 4.1 table.

    Returns:
        (11, 3) float32, seconds, raw.
    """
    seq = np.zeros((11, 3), dtype=np.float64)
    seq[0, 0] = row["H.period"]
    for t in range(1, 11):
        prev, cur = _CMU_NAMES[t - 1], _CMU_NAMES[t]
        seq[t] = [row[f"H.{cur}"], row[f"DD.{prev}.{cur}"], row[f"UD.{prev}.{cur}"]]
    return seq.astype(np.float32)


def _events_from_row(row: pd.Series, with_shift: bool = True) -> list[dict]:
    """Builds a synthetic browser event list (ms) reproducing a CMU row."""
    ref = _reference_sequence(row).astype(np.float64)
    events: list[dict] = []
    down_ms = 0.0
    for t, (key, code) in enumerate(_BROWSER):
        if t > 0:
            down_ms += ref[t, 1] * 1000.0
        up_ms = down_ms + ref[t, 0] * 1000.0
        if with_shift and key == "R":
            events.append(
                {"key": "Shift", "code": "ShiftLeft", "type": "down", "t_ms": down_ms - 40}
            )
            # Shift released before R: browsers then report the R keyup as lower-case "r".
            events.append({"key": "Shift", "code": "ShiftLeft", "type": "up", "t_ms": up_ms - 5})
            events.append({"key": "R", "code": code, "type": "down", "t_ms": down_ms})
            events.append({"key": "r", "code": code, "type": "up", "t_ms": up_ms})
        else:
            events.append({"key": key, "code": code, "type": "down", "t_ms": down_ms})
            events.append({"key": key, "code": code, "type": "up", "t_ms": up_ms})
    events.sort(key=lambda e: e["t_ms"])
    first = events[0]["t_ms"]
    for e in events:
        e["t_ms"] -= first
    return events


@pytest.fixture
def normal_row() -> pd.Series:
    h = [0.1491, 0.1069, 0.1135, 0.1059, 0.0997, 0.1165, 0.0989, 0.0944, 0.0890, 0.0910, 0.0838]
    dd = [0.0, 0.3979, 0.2488, 0.1771, 0.6029, 0.6923, 0.2133, 0.1951, 0.1592, 0.1768, 0.3017]
    return _make_row(h, dd)


@pytest.fixture
def rollover_row() -> pd.Series:
    # DD(t) < H(t-1) at several positions -> negative UD.
    h = [0.1200, 0.1500, 0.1100, 0.1300, 0.1000, 0.1400, 0.1200, 0.1100, 0.1300, 0.1000, 0.0900]
    dd = [0.0, 0.0800, 0.2000, 0.0600, 0.3000, 0.4000, 0.0900, 0.1500, 0.0700, 0.1800, 0.2500]
    return _make_row(h, dd)


@pytest.mark.parametrize("row_name", ["normal_row", "rollover_row"])
def test_matches_reference_sequence(row_name: str, request: pytest.FixtureRequest) -> None:
    row = request.getfixturevalue(row_name)
    out = events_to_sequence(_events_from_row(row))
    np.testing.assert_allclose(out, _reference_sequence(row), atol=1e-6)


def test_matches_b1_to_sequence_when_available(normal_row: pd.Series) -> None:
    try:
        from src.data.sequence import to_sequence

        expected = to_sequence(normal_row)
    except (ImportError, NotImplementedError):
        pytest.skip("B1 to_sequence not implemented yet; local reference covers the format.")
    out = events_to_sequence(_events_from_row(normal_row))
    np.testing.assert_allclose(out, np.asarray(expected, dtype=np.float32), atol=1e-6)


def test_shape_dtype_and_consistency(rollover_row: pd.Series) -> None:
    out = events_to_sequence(_events_from_row(rollover_row))
    assert out.shape == (11, 3)
    assert out.dtype == np.float32
    assert out[0, 1] == 0.0 and out[0, 2] == 0.0
    np.testing.assert_allclose(out[1:, 2], out[1:, 1] - out[:-1, 0], atol=1e-6)
    assert (out[1:, 2] < 0).any()


def test_without_shift_events(normal_row: pd.Series) -> None:
    out = events_to_sequence(_events_from_row(normal_row, with_shift=False))
    np.testing.assert_allclose(out, _reference_sequence(normal_row), atol=1e-6)


def test_backspace_raises(normal_row: pd.Series) -> None:
    events = _events_from_row(normal_row)
    events.insert(3, {"key": "Backspace", "code": "Backspace", "type": "down", "t_ms": 50.0})
    with pytest.raises(ValueError, match="Backspace"):
        events_to_sequence(events)


def test_wrong_key_raises(normal_row: pd.Series) -> None:
    events = _events_from_row(normal_row)
    for e in events:
        if e["key"] == "i":
            e["key"] = "u"
    with pytest.raises(ValueError, match="Wrong key"):
        events_to_sequence(events)


def test_wrong_order_raises(normal_row: pd.Series) -> None:
    events = _events_from_row(normal_row)
    for e in events:
        if e["key"] == "t":
            e["key"] = "i"
        elif e["key"] == "i":
            e["key"] = "t"
    with pytest.raises(ValueError, match="order"):
        events_to_sequence(events)


def test_missing_up_raises(normal_row: pd.Series) -> None:
    events = [
        e for e in _events_from_row(normal_row) if not (e["key"] == "a" and e["type"] == "up")
    ]
    with pytest.raises(ValueError, match="Missing up"):
        events_to_sequence(events)


def test_missing_down_raises(normal_row: pd.Series) -> None:
    events = [
        e for e in _events_from_row(normal_row) if not (e["key"] == "n" and e["type"] == "down")
    ]
    with pytest.raises(ValueError, match="missing down"):
        events_to_sequence(events)


def test_wrong_key_count_raises(normal_row: pd.Series) -> None:
    events = [e for e in _events_from_row(normal_row) if e["key"] != "Enter"]
    with pytest.raises(ValueError, match="Expected 11 keys"):
        events_to_sequence(events)


def test_expected_keys_constant() -> None:
    assert EXPECTED_KEYS == [".", "t", "i", "e", "5", "r", "o", "a", "n", "l", "Enter"]
