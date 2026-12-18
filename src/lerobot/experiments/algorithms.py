"""Runnable reference plugins, deliberately separate from production baselines."""

import numpy as np

from .api import Algorithm, AlgorithmMode, PolicyAction


class RandomActions(Algorithm):
    """Bounded random baseline for collection and integration checks, not an expert."""

    mode = AlgorithmMode.INFERENCE

    def act(self, observation, *, deterministic):
        return PolicyAction(self.context.environment.sample_action(self.context.rng))

    def update(self, batch):
        raise TypeError("RandomActions does not learn")

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        if state:
            raise ValueError("RandomActions has no learned state")


class LinearBC(Algorithm):
    """Small NumPy behavior-cloning example for checking the extension/runner path.

    This reference is not an implementation of the project's VLA/ACP pipeline.
    """

    mode = AlgorithmMode.OFFLINE

    def __init__(self, context):
        super().__init__(context)
        self.key = context.parameters.get("state_key", "observation.state")
        size = context.environment_spec["observations"][self.key][0]
        action_size = context.environment_spec["action_shape"][0]
        self.weights = np.zeros((size + 1, action_size), dtype=np.float64)
        self.mean = np.zeros(size)
        self.scale = np.ones(size)
        self.initialized = False
        self.lr = float(context.parameters.get("learning_rate", 0.01))
        self.action_scale = float(context.parameters.get("action_scale", 100.0))
        if self.lr <= 0 or self.action_scale <= 0:
            raise ValueError("learning_rate and action_scale must be positive")

    def _features(self, state):
        x = np.atleast_2d(state).astype(np.float64)
        return np.column_stack(((x - self.mean) / self.scale, np.ones(len(x))))

    def act(self, observation, *, deterministic):
        action = self._features(observation[self.key]) @ self.weights * self.action_scale
        return PolicyAction(action[0].astype(np.float32))

    def update(self, batch):
        state = np.asarray(batch["observations"][self.key])
        target = np.asarray(batch["actions"]) / self.action_scale
        if not self.initialized:
            self.mean = state.mean(axis=0)
            self.scale = np.maximum(state.std(axis=0), 1.0)
            self.initialized = True
        x = self._features(state)
        error = x @ self.weights - target
        loss = float(np.mean(error**2))
        gradient = 2 * x.T @ error / error.size
        self.weights -= self.lr * gradient
        return {"loss": loss}

    def state_dict(self):
        return {
            "weights": self.weights.copy(),
            "mean": self.mean.copy(),
            "scale": self.scale.copy(),
            "initialized": self.initialized,
        }

    def load_state_dict(self, state):
        if np.shape(state["weights"]) != self.weights.shape:
            raise ValueError("Checkpoint observation/action shape differs")
        self.weights = state["weights"].copy()
        self.mean, self.scale = state["mean"].copy(), state["scale"].copy()
        self.initialized = state["initialized"]


class ScriptedExpert(Algorithm):
    """Privileged simulator-state controller, for collection/reference evaluation."""

    mode = AlgorithmMode.INFERENCE

    def reset(self):
        from lerobot.simulation.expert import ScriptedExpert as Controller

        self.controller = Controller(self.context.environment.env.robot.sim)

    def act(self, observation, *, deterministic):
        env = self.context.environment.env
        targets = env.robot.sim._to_policy(env.robot.sim.data.ctrl[env.robot.sim.actuators])
        targets.update(self.controller.action())
        action = np.asarray([targets[name] for name in env.names], dtype=np.float32)
        return PolicyAction(env.encode_targets(action))

    def update(self, batch):
        raise TypeError("ScriptedExpert is not a learning algorithm")

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        if state:
            raise ValueError("Expert has no learned state")
