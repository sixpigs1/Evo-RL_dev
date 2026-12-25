"""Contract tests do not require SAPIEN; real-physics coverage is opt-in separately."""

import copy
import sys
import types

import gymnasium as gym
import numpy as np
import pytest

from lerobot.experiments.maniskill import ManiSkillEnvironment


class FakeTask(gym.Env):
    def __init__(self, max_episode_steps=3, **kwargs):
        self.action_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)
        self.limit = max_episode_steps
        self.closed = False
        self.kwargs = kwargs

    def observation(self):
        return {
            "agent": {"qpos": self.position.copy(), "qvel": self.controller.copy()},
            "extra": {"object_position": np.array([90, 80, 70], np.float32)},
            **(
                {"sensor_data": {"front": {"rgb": np.zeros((8, 9, 3), np.uint8)}}}
                if self.kwargs["obs_mode"] == "rgb"
                else {}
            ),
        }

    def reset(self, *, seed, options):
        assert options == {"reconfigure": True}
        self.position = np.array([seed % 3, 0], np.float32)
        self.controller = np.zeros(2, np.float32)
        self.steps = 0
        return self.observation(), {"reconfigure": True}

    def step(self, action):
        self.controller += action
        self.position += self.controller * 0.01
        self.steps += 1
        return self.observation(), -2.5, False, self.steps >= self.limit, {"success": True}

    def get_state_dict(self):
        # Deliberately excludes controller history: physical pose alone cannot restore it.
        return {"actors": self.position.copy()}

    def close(self):
        self.closed = True


@pytest.fixture
def tasks(monkeypatch):
    for name in [
        "mani_skill",
        "mani_skill.envs",
        "mani_skill.utils",
        "mani_skill.utils.wrappers",
        "mani_skill.utils.wrappers.gymnasium",
    ]:
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    created = []

    def make(env_id, **kwargs):
        assert env_id == "PickCube-v1"
        created.append(FakeTask(**kwargs))
        return created[-1]

    def wrap(env, **kwargs):
        assert kwargs == {"ignore_terminations": False, "record_metrics": False}
        return env

    monkeypatch.setattr(gym, "make", make)
    monkeypatch.setattr(
        "lerobot.experiments.maniskill.make_compatible_env", lambda gym, env_id, **kw: make(env_id, **kw)
    )
    sys.modules["mani_skill.utils.wrappers.gymnasium"].CPUGymWrapper = wrap
    return created


def test_default_observations_exclude_privileged_task_state(tasks):
    env = ManiSkillEnvironment()
    try:
        observation, _ = env.reset(seed=1)
        assert set(observation) == {"observation.state"}
        np.testing.assert_array_equal(observation["observation.state"], [1, 0, 0, 0])
        observation["observation.state"][:] = 123
        assert env.env.position[0] == 1
        assert env.spec["privileged_state_selected"] is False
        assert env.spec["action_semantics"] == "pd_joint_delta_pos"
        assert env.spec["action_bounds"]["low"] == [-1, -1]
    finally:
        env.close()
    assert tasks[0].closed


def test_task_state_is_only_exposed_by_explicit_selection(tasks):
    env = ManiSkillEnvironment(state_keys=["extra.object_position"])
    try:
        observation, _ = env.reset(seed=0)
        np.testing.assert_array_equal(observation["observation.state"], [90, 80, 70])
        assert env.spec["privileged_state_selected"] is True
    finally:
        env.close()


def test_drawing_default_retains_renderer_and_preserves_cpu_physics(tasks, monkeypatch):
    def make(gym, env_id, **kwargs):
        assert env_id == "DrawSVG-v1"
        return FakeTask(**kwargs)

    monkeypatch.setattr("lerobot.experiments.maniskill.make_compatible_env", make)
    env = ManiSkillEnvironment(env_id="DrawSVG-v1")
    try:
        assert env.spec["settings"]["render_backend"] == "gpu"
        assert env.spec["settings"]["sim_backend"] == "physx_cpu"
        assert set(env.reset(seed=0)[0]) == {"observation.state"}
    finally:
        env.close()


def test_rgb_is_hwc_uint8_with_selected_camera(tasks):
    env = ManiSkillEnvironment(obs_mode="rgb", cameras=["front"], render_backend="gpu")
    try:
        observation, _ = env.reset(seed=0)
        image = observation["observation.images.front"]
        assert image.shape == (8, 9, 3) and image.dtype == np.uint8
        assert "extra" not in observation and "sensor_param" not in observation
    finally:
        env.close()


def test_clipping_preserves_native_reward_success_and_timeout(tasks):
    env = ManiSkillEnvironment(max_episode_steps=1)
    try:
        _, reward, terminated, truncated, info = env.step(np.array([2, -3]))
        assert reward == -2.5  # Success does not replace the official task reward.
        assert info["is_success"] is True and not terminated and truncated
        np.testing.assert_array_equal(info["executed_action"], [1, -1])
        with pytest.raises(RuntimeError, match="Reset"):
            env.step(np.zeros(2))
    finally:
        env.close()


def test_replay_restores_hidden_controller_and_does_not_advance_global_rng(tasks):
    env = ManiSkillEnvironment()
    try:
        env.reset(seed=7)
        env.step(np.array([0.1, 0.2]))
        checkpoint = env.state_dict()
        expected = env.step(np.array([0.3, -0.2]))
        np.random.seed(41)
        before = np.random.get_state()
        env.load_state_dict(checkpoint)
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        assert before[2:] == after[2:]
        actual = env.step(np.array([0.3, -0.2]))
        np.testing.assert_array_equal(actual[0]["observation.state"], expected[0]["observation.state"])
        assert actual[1:4] == expected[1:4]
        damaged = copy.deepcopy(checkpoint)
        damaged["fingerprint"] = "tampered"
        with pytest.raises(ValueError, match="replay differs"):
            env.load_state_dict(damaged)
        changed = copy.deepcopy(checkpoint)
        changed["spec"]["action_semantics"] = "different"
        with pytest.raises(ValueError, match="version differs"):
            env.load_state_dict(changed)
    finally:
        env.close()


@pytest.mark.parametrize("action", [np.zeros(3), np.array([np.nan, 0]), np.zeros((1, 2))])
def test_bad_actions_rejected(tasks, action):
    env = ManiSkillEnvironment()
    try:
        with pytest.raises(ValueError, match="action shape"):
            env.step(action)
    finally:
        env.close()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_envs": 2},
        {"sim_backend": "physx_cuda"},
        {"obs_mode": "state"},
        {"obs_mode": "rgb"},
        {"env_kwargs": {"num_envs": 2}},
        {"max_episode_steps": 0},
        {"env_id": "DrawTriangle-v1", "render_backend": "none"},
        {"env_id": "DrawSVG-v1", "render_backend": "none"},
    ],
)
def test_unsupported_configuration_rejected_before_import(kwargs):
    with pytest.raises(ValueError):
        ManiSkillEnvironment(**kwargs)


def test_missing_observation_field_closes_environment(tasks):
    with pytest.raises(ValueError, match="Missing ManiSkill policy state"):
        ManiSkillEnvironment(state_keys=["extra.missing"])
    assert tasks[-1].closed


def test_bounded_random_actions_use_context_rng(tasks):
    from lerobot.experiments import AlgorithmContext
    from lerobot.experiments.algorithms import RandomActions

    env = ManiSkillEnvironment()
    try:
        first = RandomActions(AlgorithmContext(2, {}, env.spec, np.random.default_rng(2), env))
        second = RandomActions(AlgorithmContext(2, {}, env.spec, np.random.default_rng(2), env))
        a = first.act({}, deterministic=True).action
        np.testing.assert_array_equal(a, second.act({}, deterministic=True).action)
        assert a.shape == (2,) and np.all(a >= -1) and np.all(a <= 1)
    finally:
        env.close()
