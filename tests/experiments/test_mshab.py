"""HAB contracts without downloading apartments or importing the real simulator."""

import copy
import json
import sys
import types
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from lerobot.experiments.mshab import HABEnvironment
from tests.experiments import test_maniskill

tasks = test_maniskill.tasks


class FakeHAB(test_maniskill.FakeTask):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.task_plan = kwargs["task_plans"][0].subtasks
        self.task_ids = np.array([0, 1])[: len(self.task_plan)]

    def reset(self, **kwargs):
        self.subtask_pointer = np.array([0])
        return super().reset(**kwargs)

    def observation(self):
        raw = super().observation()
        raw["extra"].update(
            tcp_pose_wrt_base=np.zeros(7),
            obj_pose_wrt_base=np.zeros(7),
            goal_pos_wrt_base=np.ones(3),
            is_grasped=np.array([False]),
        )
        return raw

    def step(self, action):
        self.subtask_pointer[0] = min(self.steps + 1, len(self.task_plan))
        return super().step(action)


@pytest.fixture
def hab(tasks, monkeypatch, tmp_path):
    for name in ["mshab", "mshab.envs", "mshab.envs.planner"]:
        m = types.ModuleType(name)
        m.__path__ = [str(tmp_path)]
        monkeypatch.setitem(sys.modules, name, m)
    sys.modules["mani_skill"].ASSET_DIR = tmp_path
    plan = tmp_path / "plans.json"
    plan.write_text(json.dumps({"dataset": "ReplicaCADTidyHouseVal", "count": 2, "types": ["pick", "place"]}))

    def load(path):
        raw = json.loads(Path(path).read_text())
        return types.SimpleNamespace(
            dataset=raw["dataset"],
            plans=[
                types.SimpleNamespace(subtasks=[types.SimpleNamespace(type=t) for t in raw["types"]])
                for _ in range(raw["count"])
            ],
        )

    sys.modules["mshab.envs.planner"].plan_data_from_file = load

    def make(env_id, **kwargs):
        created = FakeHAB(**kwargs)
        created.env_id = env_id
        tasks.append(created)
        return created

    monkeypatch.setattr(gym, "make", make)
    return plan, tasks


def test_hab_binds_official_task_plans_and_fetch_without_a_second_loop(hab):
    path, created = hab
    env = HABEnvironment(task_plan_path=path, plan_indices=[1])
    try:
        native = created[-1]
        assert native.env_id == "SequentialTask-v0"
        assert native.kwargs["robot_uids"] == "fetch"
        assert native.kwargs["reward_mode"] == "sparse"
        assert native.limit == 400
        assert len(native.kwargs["task_plans"]) == 1
        assert native.kwargs["scene_builder_cls"] == "ReplicaCADTidyHouseVal"
        assert native.kwargs["randomize_build_configs_per_env"] is True
        assert native.kwargs["require_build_configs_repeated_equally_across_envs"] is False
        assert env.spec["backend"] == "maniskill_hab"
        assert env.spec["settings"]["hab"]["selected_plan_count"] == 1
        assert env.spec["privileged_state_selected"] is True
        obs, _ = env.reset(seed=2)
        assert set(obs) == {"observation.state", "observation.task"}
        assert "observation.images.front" not in obs
        np.testing.assert_array_equal(obs["observation.task"], [1, 0, 0, 0, 0, 0])
        obs, reward, terminated, truncated, info = env.step(np.zeros(2))
        np.testing.assert_array_equal(obs["observation.task"], [0, 1, 0, 0, 0, 0])
        assert reward == -2.5 and info["is_success"] is True
        assert not terminated and not truncated
        obs, *_ = env.step(np.zeros(2))
        np.testing.assert_array_equal(obs["observation.task"], [0, 0, 0, 0, 0, 1])
    finally:
        env.close()
    assert created[-1].closed


def test_hab_privileged_state_can_be_omitted_explicitly(hab):
    env = HABEnvironment(task_plan_path=hab[0], state_keys=["agent.qpos"], include_task_progress=False)
    try:
        assert env.spec["privileged_state_selected"] is False
        obs, _ = env.reset(seed=0)
        assert set(obs) == {"observation.state"}
        assert obs["observation.state"].shape == (2,)
    finally:
        env.close()


def test_hab_replay_and_task_plan_provenance(hab):
    path, _ = hab
    env = HABEnvironment(task_plan_path=path)
    try:
        env.step(np.zeros(2))
        state = env.state_dict()
        expected = env.step(np.ones(2))
        env.load_state_dict(state)
        actual = env.step(np.ones(2))
        for key in actual[0]:
            np.testing.assert_array_equal(actual[0][key], expected[0][key])
        changed = copy.deepcopy(state)
        changed["spec"]["settings"]["hab"]["task_plan_sha256"] = "changed"
        with pytest.raises(ValueError, match="version differs"):
            env.load_state_dict(changed)
    finally:
        env.close()


def test_hab_training_environment_uses_spawn_data_and_dense_reward(hab, tmp_path):
    path, created = hab
    path.write_text(json.dumps({"dataset": "ReplicaCADTidyHouseVal", "count": 1, "types": ["pick"]}))
    spawn = tmp_path / "spawn.pt"
    spawn.write_bytes(b"test fixture, not a real Torch file")
    env = HABEnvironment(task_plan_path=path, subtask="pick", spawn_data_path=spawn)
    try:
        assert created[-1].env_id == "PickSubtaskTrain-v0"
        assert created[-1].kwargs["spawn_data_fp"] == str(spawn)
        assert created[-1].kwargs["reward_mode"] == "normalized_dense"
        assert env.spec["settings"]["hab"]["spawn_data_sha256"]
        assert created[-1].limit == 200
    finally:
        env.close()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"task": "other"},
        {"split": "test"},
        {"subtask": "other"},
        {"plan_indices": []},
        {"plan_indices": [True]},
        {"plan_indices": [0, 0]},
        {"env_kwargs": {"task_plans": []}},
        {"robot_uids": "panda"},
        {"spawn_data_path": "wrong.pt"},
    ],
)
def test_invalid_configuration_rejected_without_importing_hab(kwargs):
    with pytest.raises(ValueError):
        HABEnvironment(**kwargs)


def test_missing_assets_and_invalid_plan_selection_fail_clearly(hab):
    path, _ = hab
    with pytest.raises(FileNotFoundError, match="task plan"):
        HABEnvironment(task_plan_path=path.with_name("missing.json"))
    with pytest.raises(ValueError, match="exceeds"):
        HABEnvironment(task_plan_path=path, plan_indices=[2])
    with pytest.raises(ValueError, match="scene builder"):
        HABEnvironment(task="set_table", task_plan_path=path)
    path.write_text(json.dumps({"dataset": "ReplicaCADTidyHouseVal", "count": 1, "types": ["pick"]}))
    with pytest.raises(FileNotFoundError, match="spawn"):
        HABEnvironment(task_plan_path=path, subtask="pick")
    with pytest.raises(ValueError, match="matching subtask"):
        HABEnvironment(task_plan_path=path, subtask="place")
