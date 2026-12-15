"""Checks that the contract skeleton imports and exposes the shared constants (A1)."""

import importlib

import pytest

from src.eval.verifier import Verifier, build_verifier
from src.utils import paths

MODULES = [
    "src.utils.paths",
    "src.utils.seed",
    "src.utils.config",
    "src.utils.io",
    "src.eval.verifier",
    "src.eval.protocol",
    "src.eval.metrics",
    "src.baselines.manhattan",
    "src.baselines.mahalanobis",
    "src.baselines.ocsvm",
    "src.models.encoders",
    "src.models.losses",
    "src.models.siamese",
    "src.data.samplers",
    "src.data.sequence",
    "src.data.events",
    "src.attacks.statistical",
    "src.attacks.gan",
    "src.train",
    "src.inference",
    "scripts.download_cmu",
    "scripts.freeze_requirements",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    importlib.import_module(name)


def test_verifier_subclasses() -> None:
    from src.baselines.mahalanobis import MahalanobisVerifier
    from src.baselines.manhattan import ManhattanScaledVerifier
    from src.baselines.ocsvm import OCSVMVerifier
    from src.models.siamese import SiameseVerifier

    for cls in (ManhattanScaledVerifier, MahalanobisVerifier, OCSVMVerifier, SiameseVerifier):
        assert issubclass(cls, Verifier)


def test_shared_constants() -> None:
    from src.data.events import EXPECTED_KEYS
    from src.data.sequence import CMU_TIMING_COLUMNS, KEYS

    assert len(KEYS) == len(EXPECTED_KEYS) == 11
    assert len(CMU_TIMING_COLUMNS) == 31 == len(set(CMU_TIMING_COLUMNS))
    expected = [f"H.{KEYS[0]}"]
    for prev, key in zip(KEYS, KEYS[1:], strict=False):
        expected += [f"DD.{prev}.{key}", f"UD.{prev}.{key}", f"H.{key}"]
    assert CMU_TIMING_COLUMNS == expected


def test_paths_are_inside_repo() -> None:
    for name in dir(paths):
        value = getattr(paths, name)
        if name.isupper() and name != "ROOT":
            assert paths.ROOT in value.parents


def test_build_verifier_rejects_bad_input(tmp_path) -> None:
    with pytest.raises(ValueError, match="unknown"):
        build_verifier({"kind": "knn"})
    with pytest.raises(ValueError, match="run_dir"):
        build_verifier({"kind": "siamese"})


def test_seed_is_reproducible() -> None:
    import numpy as np
    import torch

    from src.utils.seed import set_seed

    set_seed(42)
    a = (np.random.rand(3), torch.rand(3))  # noqa: NPY002
    set_seed(42)
    b = (np.random.rand(3), torch.rand(3))  # noqa: NPY002
    np.testing.assert_array_equal(a[0], b[0])
    assert torch.equal(a[1], b[1])


def test_download_checks_md5(tmp_path) -> None:
    import hashlib

    from scripts.download_cmu import download

    src = tmp_path / "source.csv"
    src.write_bytes(b"subject,sessionIndex,rep\n")
    good = hashlib.md5(src.read_bytes()).hexdigest()
    dest = tmp_path / "raw" / "data.csv"
    with pytest.raises(ValueError, match="MD5"):
        download(src.as_uri(), dest, "0" * 32)
    assert not dest.exists() and not dest.with_name("data.csv.part").exists()
    assert download(src.as_uri(), dest, good) == dest
    assert dest.read_bytes() == src.read_bytes()
