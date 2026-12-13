"""Adapters keep policy observations separate from simulator diagnostics."""

import numpy as np


class MujocoEnvironment:
    def __init__(self, robot, joint_target_ranges=None):
        from lerobot.simulation.gym_env import JointTargetEnv
        from lerobot.simulation.replay import config_from_metadata

        self.env = JointTargetEnv.for_simulation(
            config_from_metadata(robot),
            target_ranges=joint_target_ranges,
        )
        self.env.reset(seed=robot.get("seed", 0))

    @staticmethod
    def _observation(raw):
        return {
            "observation.state": raw["agent_pos"].copy(),
            **{"observation.images." + key: value.copy() for key, value in raw.get("pixels", {}).items()},
        }

    @property
    def spec(self):
        from lerobot.simulation.assets import REVISION

        return {
            "instruction": self.env.task,
            "mujoco": self.env.robot.sim.mj.__version__,
            "menagerie": REVISION,
            "scene_version": self.env.robot.sim.task.scene_version,
            "observations": {
                "observation.state": [len(self.env.names)],
                **{"observation.images." + key: list(shape) for key, shape in self.env.images.items()},
            },
            "action_shape": list(self.env.action_space.shape),
            "action_names": list(self.env.names),
            "action_semantics": "normalized_absolute_joint_targets"
            if self.env.target_ranges
            else "absolute_joint_targets",
            "robot": self.env.robot.sim.scene_signature(),
        }

    def reset(self, *, seed):
        raw, info = self.env.reset(seed=seed)
        return self._observation(raw), info

    def step(self, action):
        raw, reward, terminated, truncated, info = self.env.step(action)
        return self._observation(raw), reward, terminated, truncated, info

    def sample_action(self, rng):
        low, high = self.env.action_space.low, self.env.action_space.high
        if not np.isfinite(low).all() or not np.isfinite(high).all():
            raise ValueError("Warmup requires finite joint_target_ranges")
        return rng.uniform(low, high).astype(np.float32)

    def state_dict(self):
        return self.env.robot.sim.snapshot()

    def load_state_dict(self, state):
        self.env.robot.sim.restore(state)
        self.env.steps = self.env.robot.sim.steps

    def close(self):
        self.env.close()


def make_mujoco(parameters):
    return MujocoEnvironment(**parameters)
