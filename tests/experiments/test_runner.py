import copy
import json
from pathlib import Path

import numpy as np
import pytest

from lerobot.experiments.config import resolve, validate
from lerobot.experiments.runner import run_experiment
from lerobot.experiments.storage import RunLock, load_checkpoint

FIXTURES = "tests.experiments.fixtures:"


def configuration(tmp_path):
    x = np.linspace(-1, 1, 40, dtype=np.float32).reshape(-1, 1)
    dataset = tmp_path / "data.npz"
    np.savez(dataset, **{"observation.state": x, "action": x * 2})
    return {
        "schema_version": 1,
        "name": "test",
        "seed": 9,
        "working_dir": str(tmp_path),
        "environment": {"factory": FIXTURES + "make_environment"},
        "stages": [
            {
                "id": "train",
                "kind": "train",
                "checkpoint_every": 2,
                "algorithm": {
                    "factory": FIXTURES + "InterruptibleBC",
                    "parameters": {
                        "failure_marker": str(tmp_path / "failure"),
                        "action_scale": 1,
                    },
                },
                "dataset": {"format": "npz", "path": "data.npz"},
                "training": {"mode": "offline", "updates": 8, "batch_size": 4},
            }
        ],
    }


def invoke(config, tmp_path, name, resume=False):
    return run_experiment(
        config,
        config_path=tmp_path / "workflow.json",
        run_dir=tmp_path / name,
        resume=resume,
    )


def test_offline_resume_is_exact_and_metrics_do_not_duplicate(tmp_path):
    config = configuration(tmp_path)
    (tmp_path / "failure").touch()
    expected = invoke(config, tmp_path, "full")
    (tmp_path / "failure").unlink()
    with pytest.raises(KeyboardInterrupt):
        invoke(config, tmp_path, "resumed")
    manifest = json.loads((tmp_path / "resumed/manifest.json").read_text())
    assert manifest["status"] == "interrupted"
    actual = invoke(config, tmp_path, "resumed", resume=True)
    first = load_checkpoint(expected["stages"]["train"]["outputs"]["checkpoint"])
    second = load_checkpoint(actual["stages"]["train"]["outputs"]["checkpoint"])
    np.testing.assert_array_equal(first["algorithm_state"]["weights"], second["algorithm_state"]["weights"])
    assert second["loop_state"]["updates"] == 8
    metrics = [
        json.loads(line)
        for line in (tmp_path / "resumed/stages/train/metrics.jsonl").read_text().splitlines()
    ]
    assert [row["updates"] for row in metrics] == list(range(1, 9))
    assert actual["stages"]["train"]["attempts"] == 2


@pytest.mark.parametrize("mode", ["off_policy", "on_policy"])
def test_native_online_checkpoint_resume(tmp_path, mode):
    config = configuration(tmp_path)
    stage = config["stages"][0]
    stage.pop("dataset")
    stage["algorithm"] = {
        "factory": FIXTURES + "InterruptibleOnline",
        "parameters": {"mode": mode, "failure_marker": str(tmp_path / "failure")},
    }
    stage["training"] = {"mode": mode, "steps": 12}
    stage["training"].update({"batch_size": 2} if mode == "off_policy" else {"rollout_steps": 4})
    (tmp_path / "failure").touch()
    full = invoke(config, tmp_path, "full")
    (tmp_path / "failure").unlink()
    with pytest.raises(KeyboardInterrupt):
        invoke(config, tmp_path, "resumed")
    resumed = invoke(config, tmp_path, "resumed", resume=True)
    a = load_checkpoint(full["stages"]["train"]["outputs"]["checkpoint"])
    b = load_checkpoint(resumed["stages"]["train"]["outputs"]["checkpoint"])
    assert a["loop_state"]["interactions"] == b["loop_state"]["interactions"] == 12
    for x, y in zip(a["algorithm_state"]["history"], b["algorithm_state"]["history"], strict=True):
        np.testing.assert_array_equal(
            x["observations"]["observation.state"],
            y["observations"]["observation.state"],
        )


def test_finished_stage_is_not_rerun_and_changed_outputs_require_review(tmp_path):
    config = configuration(tmp_path)
    (tmp_path / "failure").touch()
    manifest = invoke(config, tmp_path, "run")
    assert invoke(config, tmp_path, "run", True)["stages"]["train"]["attempts"] == 1
    metrics = Path(manifest["stages"]["train"]["outputs"]["metrics"])
    metrics.write_text("altered")
    with pytest.raises(ValueError, match="changed"):
        invoke(config, tmp_path, "run", True)
    assert metrics.read_text() == "altered"
    with pytest.raises(ValueError, match="inspect manually"):
        invoke(config, tmp_path, "run", True)


def test_config_and_dataset_changes_refused(tmp_path):
    config = configuration(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        invoke(config, tmp_path, "run")
    changed = copy.deepcopy(config)
    changed["seed"] += 1
    with pytest.raises(ValueError, match="configuration changed"):
        invoke(changed, tmp_path, "run", True)
    (tmp_path / "data.npz").write_bytes(b"altered")
    with pytest.raises(ValueError, match="Dataset contents changed"):
        invoke(config, tmp_path, "run", True)


def test_collect_train_evaluate_pipeline(tmp_path):
    config = configuration(tmp_path)
    algorithm = {
        "factory": "lerobot.experiments.algorithms:LinearBC",
        "parameters": {"action_scale": 1},
    }
    config["stages"] = [
        {
            "id": "collect",
            "kind": "collect",
            "episodes": 2,
            "max_steps": 3,
            "algorithm": {
                "factory": FIXTURES + "CountingAlgorithm",
                "parameters": {"mode": "inference"},
            },
        },
        {
            "id": "train",
            "kind": "train",
            "algorithm": algorithm,
            "dataset": {"format": "npz", "path": "${stages.collect.dataset}"},
            "training": {"mode": "offline", "updates": 5, "batch_size": 3},
        },
        {
            "id": "evaluate",
            "kind": "evaluate",
            "episodes": 2,
            "max_steps": 3,
            "algorithm": algorithm,
            "checkpoint": "${stages.train.checkpoint}",
        },
    ]
    manifest = invoke(config, tmp_path, "run")
    assert manifest["status"] == "succeeded"
    for record in manifest["stages"].values():
        assert record["status"] == "succeeded"
    result = json.loads(Path(manifest["stages"]["evaluate"]["outputs"]["summary"]).read_text())
    assert [row["seed"] for row in result["per_episode"]] == [10000, 10001]


def test_run_lock_prevents_concurrent_writer(tmp_path):
    with (
        RunLock(tmp_path),
        pytest.raises(RuntimeError, match="already active"),
        RunLock(tmp_path),
    ):
        pass


@pytest.mark.parametrize("field,value", [("unknown", 1), ("seed", -1)])
def test_invalid_configuration_rejected(tmp_path, field, value):
    config = configuration(tmp_path)
    config[field] = value
    with pytest.raises(ValueError):
        validate(config)


def test_reference_errors_and_typed_values(tmp_path):
    assert resolve("${seed}", {"seed": 5}) == 5
    assert resolve("--seed=${seed}", {"seed": 5}) == "--seed=5"
    config = configuration(tmp_path)
    config["stages"][0]["dataset"]["path"] = "${stages.later.dataset}"
    with pytest.raises(ValueError, match="earlier stage"):
        validate(config)


def test_resume_refuses_changed_python_platform(tmp_path, monkeypatch):
    config = configuration(tmp_path)
    (tmp_path / "failure").touch()
    invoke(config, tmp_path, "run")
    monkeypatch.setattr("lerobot.experiments.runner.platform.platform", lambda: "different-platform")
    with pytest.raises(ValueError, match="Python/platform changed"):
        invoke(config, tmp_path, "run", True)
