"""Tests for scripts/run_all.py (A7): step order, skip rules and the runner."""

import json
import subprocess
from pathlib import Path

import pytest

from scripts import run_all
from scripts.run_all import Step, build_plan, is_done, run_plan
from src.utils.paths import CONFIGS


def _names(plan: list[Step]) -> list[str]:
    return [step.name for step in plan]


def _index(plan: list[Step], name: str) -> int:
    return _names(plan).index(name)


def _test_split_steps(plan: list[Step]) -> list[Step]:
    """Evaluation steps on the test split (forgery generation is not an evaluation)."""
    return [
        s
        for s in plan
        if s.args[0] == "src.eval.protocol"
        and "--split" in s.args
        and s.args[s.args.index("--split") + 1] == "test"
    ]


def test_default_plan_order(tmp_path: Path) -> None:
    plan = build_plan(full=False, runs_dir=tmp_path)
    names = _names(plan)
    assert names[:3] == ["download CMU", "splits", "preprocess"]
    # Defense training needs the training forgeries.
    assert _index(plan, "forgery_stat [train]") < _index(plan, "train lstm_defense")
    assert _index(plan, "train lstm_best") < _index(plan, "eval lstm_best [val]")
    assert names[-4:] == ["A6 analysis", "report tables", "report figures", "demo threshold"]


def test_default_plan_trains_only_tracked_models(tmp_path: Path) -> None:
    trained = [
        s.name for s in build_plan(full=False, runs_dir=tmp_path) if s.args[0] == "src.train"
    ]
    assert trained == ["train lstm_best", "train lstm_defense"]


def test_every_val_step_comes_before_any_test_step(tmp_path: Path) -> None:
    for full in (False, True):
        plan = build_plan(full=full, runs_dir=tmp_path)
        test_steps = _test_split_steps(plan)
        assert test_steps
        first_test = plan.index(test_steps[0])
        later = plan[first_test:]
        assert not any(s.args[0] == "src.train" for s in later)
        assert not any("val" in s.args for s in later)


def test_test_split_never_runs_for_grid_or_lstm_base(tmp_path: Path) -> None:
    plan = build_plan(full=True, runs_dir=tmp_path)
    configs = [s.args[s.args.index("--config") + 1] for s in _test_split_steps(plan)]
    assert configs
    assert not any("grid" in c or "lstm_base" in c for c in configs)


def test_full_plan_adds_grid_ablation_and_lstm_base(tmp_path: Path) -> None:
    default = build_plan(full=False, runs_dir=tmp_path)
    full = build_plan(full=True, runs_dir=tmp_path)
    trained = [s.name for s in full if s.args[0] == "src.train"]
    n_grid = len(list((CONFIGS / "grid").glob("*.yaml")))
    n_abl = len(list((CONFIGS / "ablation").glob("*.yaml")))
    assert n_grid == 12 and n_abl == 4
    assert len(trained) == 2 + 1 + n_grid + n_abl
    assert "train lstm_base" in trained
    assert _index(full, "grid ranking") < _index(full, "train lstm_best")
    assert len(full) > len(default)


def test_robustness_config_is_used_when_present(tmp_path: Path) -> None:
    plan = build_plan(full=True, runs_dir=tmp_path)
    by_name = {s.name: s for s in plan}
    best = by_name["eval lstm_best [test]"]
    assert "configs/robustness/lstm_best.yaml" in best.args
    assert best.attack == "forgery_stat"
    # No robustness config for this ablation: base config, no attack required.
    contrastive = by_name["eval abl_contrastive [test]"]
    assert "configs/ablation/abl_contrastive.yaml" in contrastive.args
    assert contrastive.attack is None


def test_k_sweep_uses_base_config(tmp_path: Path) -> None:
    by_name = {s.name: s for s in build_plan(runs_dir=tmp_path)}
    step = by_name["eval lstm_best [test, k=5]"]
    assert step.args[-2:] == ("--k", "5")
    assert "configs/lstm_best.yaml" in step.args
    assert step.outputs == (tmp_path / "lstm_best" / "metrics_test_k5.json",)


def test_tracked_models_need_model_file(tmp_path: Path) -> None:
    by_name = {s.name: s for s in build_plan(full=True, runs_dir=tmp_path)}
    assert tmp_path / "lstm_best" / "model.pt" in by_name["train lstm_best"].outputs
    assert by_name["train abl_mlp"].outputs == (tmp_path / "abl_mlp" / "metrics_val.json",)


def test_is_done_rules(tmp_path: Path) -> None:
    metrics = tmp_path / "metrics_test.json"
    assert not is_done(Step("always", ("x",)))
    assert not is_done(Step("missing", ("x",), (metrics,)))
    metrics.write_text(json.dumps({"eer": 0.1, "attacks": {}}), encoding="utf-8")
    assert is_done(Step("plain", ("x",), (metrics,)))
    assert not is_done(Step("needs attack", ("x",), (metrics,), "forgery_stat"))
    metrics.write_text(json.dumps({"attacks": {"forgery_stat": {"asr": 0.5}}}), encoding="utf-8")
    assert is_done(Step("has attack", ("x",), (metrics,), "forgery_stat"))
    metrics.write_text("{broken", encoding="utf-8")
    assert not is_done(Step("broken", ("x",), (metrics,), "forgery_stat"))


class _Recorder:
    def __init__(self, fail_on: str | None = None) -> None:
        self.calls: list[list[str]] = []
        self.fail_on = fail_on

    def __call__(self, cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        self.calls.append(cmd)
        code = 3 if self.fail_on is not None and self.fail_on in cmd else 0
        return subprocess.CompletedProcess(cmd, code)


def test_run_plan_skips_done_steps_and_stops_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    done = tmp_path / "done.txt"
    done.write_text("x", encoding="utf-8")
    plan = [
        Step("done", ("mod.done",), (done,)),
        Step("first", ("mod.first",)),
        Step("fails", ("mod.fails",)),
        Step("never", ("mod.never",)),
    ]
    recorder = _Recorder(fail_on="mod.fails")
    monkeypatch.setattr(run_all.subprocess, "run", recorder)
    assert run_plan(plan) == 3
    modules = [cmd[2] for cmd in recorder.calls]
    assert modules == ["mod.first", "mod.fails"]
    assert all(cmd[1] == "-m" for cmd in recorder.calls)


def test_dry_run_runs_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _Recorder()
    monkeypatch.setattr(run_all.subprocess, "run", recorder)
    assert run_plan(build_plan(full=True, runs_dir=tmp_path), dry_run=True) == 0
    assert recorder.calls == []
