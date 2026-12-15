"""Tests for save_npz / load_npz schema checks (A1, contract 4.3 and 8)."""

from pathlib import Path

import numpy as np
import pytest

from src.utils.io import NPZ_KEYS, load_npz, save_npz


def _sample(n: int = 4) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {
        "X": rng.uniform(0.01, 0.3, size=(n, 11, 3)).astype(np.float32),
        "subject": np.full(n, "s002"),
        "session": np.ones(n, dtype=np.int16),
        "rep": np.arange(1, n + 1, dtype=np.int16),
        "source": np.full(n, "cmu"),
        "target": np.full(n, "s002"),
    }


def test_round_trip(tmp_path: Path) -> None:
    data = _sample()
    path = tmp_path / "sub" / "cmu.npz"
    save_npz(path, data)
    loaded = load_npz(path)
    assert set(loaded) == set(NPZ_KEYS)
    for key in NPZ_KEYS:
        assert loaded[key].dtype == data[key].dtype
        np.testing.assert_array_equal(loaded[key], data[key])


def test_empty_file_round_trip(tmp_path: Path) -> None:
    data = _sample(0)
    save_npz(tmp_path / "empty.npz", data)
    assert load_npz(tmp_path / "empty.npz")["X"].shape == (0, 11, 3)


@pytest.mark.parametrize("key", NPZ_KEYS)
def test_missing_key_raises(tmp_path: Path, key: str) -> None:
    data = _sample()
    del data[key]
    with pytest.raises(ValueError, match="missing"):
        save_npz(tmp_path / "bad.npz", data)
    assert not (tmp_path / "bad.npz").exists()


def test_load_rejects_missing_key(tmp_path: Path) -> None:
    data = _sample()
    del data["target"]
    path = tmp_path / "bad.npz"
    np.savez(path, **data)  # bypass save_npz validation
    with pytest.raises(ValueError, match="missing"):
        load_npz(path)


def test_load_rejects_wrong_shape(tmp_path: Path) -> None:
    data = _sample()
    data["X"] = np.zeros((4, 31), dtype=np.float32)
    path = tmp_path / "bad.npz"
    np.savez(path, **data)
    with pytest.raises(ValueError, match="shape"):
        load_npz(path)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("X", np.zeros((4, 11, 3), dtype=np.float64)),
        ("X", np.zeros((4, 3, 11), dtype=np.float32)),
        ("X", np.full((4, 11, 3), np.nan, dtype=np.float32)),
        ("session", np.ones(4, dtype=np.int64)),
        ("rep", np.ones(3, dtype=np.int16)),
        ("subject", np.ones(4, dtype=np.int16)),
        ("source", np.array(["unknown"] * 4)),
    ],
)
def test_bad_field_raises(tmp_path: Path, key: str, value: np.ndarray) -> None:
    data = _sample()
    data[key] = value
    with pytest.raises(ValueError):
        save_npz(tmp_path / "bad.npz", data)


def test_extra_key_raises(tmp_path: Path) -> None:
    data = _sample()
    data["label"] = np.zeros(4, dtype=np.int16)
    with pytest.raises(ValueError, match="unexpected"):
        save_npz(tmp_path / "bad.npz", data)
