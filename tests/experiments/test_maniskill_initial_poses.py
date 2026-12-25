"""Actual native task equivalence and warning checks, without motion planning."""

import logging
import os

import numpy as np
import pytest

from lerobot.experiments.experts import MANISKILL_SOLUTIONS
from lerobot.experiments.maniskill_compat import make_compatible_env

pytestmark = pytest.mark.skipif(
    os.environ.get("EVO_RUN_MANISKILL_INITIAL_POSES") != "1", reason="Requires real SAPIEN/Vulkan"
)


def assert_tree_equal(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_tree_equal(left[key], right[key])
    else:
        if hasattr(left, "detach"):
            left = left.detach().cpu().numpy()
            right = right.detach().cpu().numpy()
        np.testing.assert_allclose(left, right, rtol=0, atol=1e-6)


@pytest.mark.parametrize("task", list(MANISKILL_SOLUTIONS))
def test_build_poses_preserve_native_seeded_state_and_first_step(task):
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401
    from mani_skill import logger
    from mani_skill.utils.registration import REGISTERED_ENVS

    warnings = []

    class Capture(logging.Handler):
        def emit(self, record):
            warnings.append(record.getMessage())

    kwargs = {
        "robot_uids": MANISKILL_SOLUTIONS[task][0],
        "control_mode": "pd_joint_pos",
        "obs_mode": "state_dict",
        "reward_mode": "sparse",
        "sim_backend": "physx_cpu",
        "render_backend": "gpu" if task.startswith("Draw") else "none",
        "num_envs": 1,
    }
    cls = REGISTERED_ENVS[task].cls
    baseline = fixed = None
    handler = Capture()
    try:
        baseline = gym.make(task, **kwargs)
        before, _ = baseline.reset(seed=7)
        logger.addHandler(handler)
        try:
            fixed = make_compatible_env(gym, task, **kwargs)
            after, _ = fixed.reset(seed=7)
        finally:
            logger.removeHandler(handler)
        assert not any("No initial pose" in w or "not in the task's list" in w for w in warnings), warnings
        assert_tree_equal(before, after)
        assert_tree_equal(baseline.unwrapped.get_state_dict(), fixed.unwrapped.get_state_dict())
        qpos = baseline.unwrapped.agent.robot.get_qpos().detach().cpu().numpy().reshape(-1)
        action = (qpos[:7] if kwargs["robot_uids"] == "panda_stick" else np.r_[qpos[:7], 1.0]).astype(
            np.float32
        )
        expected, actual = baseline.step(action), fixed.step(action)
        for x, y in zip(expected, actual, strict=True):
            assert_tree_equal(x, y)
        assert REGISTERED_ENVS[task].cls is cls
    finally:
        if fixed is not None:
            fixed.close()
        if baseline is not None:
            baseline.close()
