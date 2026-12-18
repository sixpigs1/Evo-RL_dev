"""Opt-in actual Fetch/ReplicaCAD/HAB physics checks, using official val plan 0."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from lerobot.experiments.mshab import HABEnvironment
from lerobot.experiments.runner import run_experiment
from lerobot.experiments.storage import artifact

pytestmark = pytest.mark.skipif(
    os.environ.get("EVO_RUN_MSHAB") != "1",
    reason="Set EVO_RUN_MSHAB=1 with the documented HAB assets/runtime",
)


@pytest.mark.parametrize("task", ["tidy_house", "prepare_groceries", "set_table"])
def test_real_hab_tasks_replay_and_following_transition(task):
    env = HABEnvironment(task, plan_indices=[0], max_episode_steps=3)
    try:
        obs, _ = env.reset(seed=4)
        assert set(obs) == {"observation.state", "observation.task"}
        assert env.spec["backend"] == "maniskill_hab"
        assert env.spec["settings"]["robot_uids"] == "fetch"
        assert env.spec["privileged_state_selected"] is True
        action = np.zeros(env.spec["action_shape"], np.float32)
        env.step(action)
        state = env.state_dict()
        expected = env.step(action)
        env.load_state_dict(state)
        actual = env.step(action)
        for key in actual[0]:
            np.testing.assert_array_equal(actual[0][key], expected[0][key])
        assert actual[1:4] == expected[1:4]
        assert "subtask" in actual[4] and "subtask_type" in actual[4]
        assert isinstance(actual[4]["is_success"], bool)
        assert env.step(action)[3] is True
        with pytest.raises(RuntimeError, match="Reset"):
            env.step(action)
    finally:
        env.close()


def test_real_hab_rgb_observation_boundary():
    env = HABEnvironment(
        plan_indices=[0],
        max_episode_steps=2,
        obs_mode="rgb",
        render_backend="sapien_cpu",
        state_keys=["agent.qpos", "agent.qvel"],
        include_task_progress=False,
        env_kwargs={"sensor_configs": {"width": 64, "height": 64}},
    )
    try:
        obs, _ = env.reset(seed=0)
        assert env.spec["privileged_state_selected"] is False
        cameras = [k for k in obs if k.startswith("observation.images.")]
        assert cameras
        assert set(obs) == {"observation.state", *cameras}
        for key in cameras:
            assert obs[key].shape == (64, 64, 3) and obs[key].dtype == np.uint8
        env.step(np.zeros(env.spec["action_shape"], np.float32))
    finally:
        env.close()


def test_real_hab_collect_train_evaluate_and_completed_resume(tmp_path):
    root = Path(__file__).resolve().parents[2]
    path = root / "examples/experiments/mshab_smoke.json"
    config = json.loads(path.read_text())
    config["working_dir"] = str(root)
    run_dir = tmp_path / "pipeline"
    manifest = run_experiment(config, config_path=path, run_dir=run_dir)
    assert manifest["status"] == "succeeded"
    with np.load(manifest["stages"]["collect"]["outputs"]["dataset"], allow_pickle=False) as data:
        assert len(data["action"]) == 4
    metrics = Path(manifest["stages"]["train"]["outputs"]["metrics"])
    assert len(metrics.read_text().splitlines()) == 4
    summary = json.loads(Path(manifest["stages"]["evaluate"]["outputs"]["summary"]).read_text())
    assert [row["seed"] for row in summary["per_episode"]] == [10000]
    before = {
        str(p): (artifact(p), p.stat().st_mtime_ns)
        for p in run_dir.rglob("*")
        if p.is_file() and "stages" in p.parts
    }
    resumed = run_experiment(config, config_path=path, run_dir=run_dir, resume=True)
    after = {
        str(p): (artifact(p), p.stat().st_mtime_ns)
        for p in run_dir.rglob("*")
        if p.is_file() and "stages" in p.parts
    }
    assert before == after
    assert all(stage["attempts"] == 1 for stage in resumed["stages"].values())


def test_real_hab_pick_training_environment():
    env = HABEnvironment(subtask="pick", plan_indices=[0], max_episode_steps=2)
    try:
        obs, _ = env.reset(seed=0)
        assert obs["observation.task"][0] == 1
        assert env.spec["settings"]["env_id"] == "PickSubtaskTrain-v0"
        assert env.spec["settings"]["reward_mode"] == "normalized_dense"
        assert env.spec["settings"]["hab"]["spawn_data_sha256"]
        result = env.step(np.zeros(env.spec["action_shape"], np.float32))
        assert np.isfinite(result[1])
        assert "robot_force" in result[4]
    finally:
        env.close()
