"""Real CPU transport checks; the planner double is NOT an official task expert."""

import os
import sys
import types

import numpy as np
import pytest

from lerobot.experiments import AlgorithmContext, experts
from lerobot.experiments.maniskill import ManiSkillEnvironment

pytestmark = pytest.mark.skipif(
    os.environ.get("EVO_RUN_MANISKILL_TRANSPORT") != "1",
    reason="Opt-in real ManiSkill physics with an explicitly labelled planner double",
)


@pytest.mark.parametrize("task", list(experts.MANISKILL_SOLUTIONS))
def test_native_physics_expert_transport_with_planner_double(task, monkeypatch):
    def solve(episode, *, seed, debug, vis):
        episode.reset(seed=seed)
        qpos = episode.unwrapped.agent.robot.get_qpos().detach().cpu().numpy().reshape(-1)
        hold = qpos[:7] if experts.MANISKILL_SOLUTIONS[task][0] == "panda_stick" else np.r_[qpos[:7], 1.0]
        return episode.step(hold)

    monkeypatch.setattr(experts, "_load_solver", lambda selection: (solve, {"planner_test_double": True}))
    monkeypatch.setitem(sys.modules, "mplib", types.SimpleNamespace())
    robot, _ = experts.MANISKILL_SOLUTIONS[task]
    env = ManiSkillEnvironment(
        env_id=task, robot_uids=robot, control_mode="pd_joint_pos", reward_mode="sparse", max_episode_steps=4
    )
    try:
        observation, _ = env.reset(seed=7)
        algorithm = experts.make_expert(AlgorithmContext(0, {}, env.spec, np.random.default_rng(0), env))
        assert algorithm.expert_selection["planner_test_double"] is True
        while True:
            action = algorithm.act(observation, deterministic=True).action
            observation, reward, terminated, truncated, info = env.step(action)
            assert np.isfinite(reward)
            if terminated or truncated:
                break
        state = algorithm.state_dict()
        assert state["cursor"] == len(env._actions)
        assert state["final_fingerprint"] == env._current_fingerprint()
    finally:
        env.close()
