"""Owner: A1 (Ahmet). Checks the .npz data contract (section 4.3)."""

import numpy as np
import pytest

from src.utils.io import load_npz, save_npz


def _sample(n: int = 4) -> dict:
    rng = np.random.default_rng(0)
    return {
        "X": rng.random((n, 11, 3)),
        "subject": ["s002"] * n,
        "session": [1] * n,
        "rep": list(range(1, n + 1)),
        "source": ["cmu"] * n,
        "target": ["s002"] * n,
    }


def test_round_trip(tmp_path):
    path = tmp_path / "d.npz"
    save_npz(path, **_sample())
    data = load_npz(path)
    assert data["X"].shape == (4, 11, 3)
    assert data["X"].dtype == np.float32
    assert data["session"].dtype == np.int16
    assert data["subject"][0] == "s002"
    assert data["rep"].tolist() == [1, 2, 3, 4]


def test_wrong_shape_rejected(tmp_path):
    d = _sample()
    d["X"] = np.zeros((4, 10, 3))
    with pytest.raises(ValueError):
        save_npz(tmp_path / "d.npz", **d)


def test_unknown_source_rejected(tmp_path):
    d = _sample()
    d["source"] = ["typo"] * 4
    with pytest.raises(ValueError):
        save_npz(tmp_path / "d.npz", **d)


def test_length_mismatch_rejected(tmp_path):
    d = _sample()
    d["rep"] = [1, 2]
    with pytest.raises(ValueError):
        save_npz(tmp_path / "d.npz", **d)


def test_missing_key_rejected_on_load(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, X=np.zeros((1, 11, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        load_npz(path)


def test_nan_rejected(tmp_path):
    d = _sample()
    d["X"][0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        save_npz(tmp_path / "d.npz", **d)
