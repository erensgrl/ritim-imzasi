"""Owner: A2 (Ahmet). Checks the user split (section 4.4)."""

from scripts.make_splits import make_splits
from src.data.sequence import CMU_TIMING_COLUMNS

SUBJECTS = [f"s{i:03d}" for i in range(2, 53)]  # 51 fake ids


def test_sizes_and_disjoint():
    c = make_splits(SUBJECTS)["cmu"]
    train, val, test = set(c["train_users"]), set(c["val_users"]), set(c["test_users"])
    assert (len(train), len(val), len(test)) == (35, 5, 11)
    assert not (train & val or train & test or val & test)
    assert train | val | test == set(SUBJECTS)


def test_deterministic_and_order_independent():
    a = make_splits(SUBJECTS)
    b = make_splits(list(reversed(SUBJECTS)))
    assert a == b


def test_cmu_columns_contract():
    assert len(CMU_TIMING_COLUMNS) == 31
    assert CMU_TIMING_COLUMNS[:4] == ["H.period", "DD.period.t", "UD.period.t", "H.t"]
    assert CMU_TIMING_COLUMNS[-1] == "H.Return"
    assert "DD.five.Shift.r" in CMU_TIMING_COLUMNS
