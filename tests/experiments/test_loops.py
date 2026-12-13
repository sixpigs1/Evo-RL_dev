import copy

import numpy as np
import pytest

from lerobot.experiments import Algorithm, AlgorithmContext, AlgorithmMode, PolicyAction
from lerobot.experiments.algorithms import LinearBC
from lerobot.experiments.data import NpzDataset, ReplayBuffer
from lerobot.experiments.loops import train_offline, train_online


class TinyEnvironment:
    spec = {"observations": {"observation.state": [1]}, "action_shape": [1]}

    def reset(self, *, seed):
        self.position = float(seed % 3)
        self.steps = 0
        return {"observation.state": np.array([self.position], np.float32)}, {}

    def step(self, action):
        self.position += float(action[0])
        self.steps += 1
        obs = {"observation.state": np.array([self.position], np.float32)}
        return (
            obs,
            -(self.position**2),
            False,
            self.steps == 3,
            {"executed_action": action},
        )

    def sample_action(self, rng):
        return rng.uniform(-1, 1, 1).astype(np.float32)

    def state_dict(self):
        return {"position": self.position, "steps": self.steps}

    def load_state_dict(self, state):
        self.position, self.steps = state["position"], state["steps"]

    def close(self):
        pass


def make_tiny(parameters):
    return TinyEnvironment()


class CountingAlgorithm(Algorithm):
    """Records exact sampled inputs so interrupted and uninterrupted runs can compare."""

    def __init__(self, context):
        super().__init__(context)
        self.mode = AlgorithmMode(context.parameters["mode"])
        self.history = []

    def act(self, observation, *, deterministic):
        return PolicyAction(np.array([0.1], np.float32), {"log_prob": -0.5})

    def update(self, batch):
        self.history.append(copy.deepcopy(batch))
        return {"updates": len(self.history)}

    def state_dict(self):
        return {"history": copy.deepcopy(self.history)}

    def load_state_dict(self, state):
        self.history = copy.deepcopy(state["history"])


def context(mode):
    return AlgorithmContext(7, {"mode": mode}, TinyEnvironment.spec, np.random.default_rng(7))


@pytest.mark.parametrize("mode", ["off_policy", "on_policy"])
def test_online_resume_preserves_sampling_rollouts_and_terminal_observation(mode):
    cfg = {
        "steps": 9,
        "batch_size": 2,
        "capacity": 20,
        "rollout_steps": 4,
        "learning_starts": 2,
    }
    full = CountingAlgorithm(context(mode))
    state_full = train_online(full, TinyEnvironment(), cfg, None, lambda *_: None)
    partial = CountingAlgorithm(context(mode))
    checkpoint = {}

    def stop(state, metrics):
        checkpoint.update(
            state=copy.deepcopy(state),
            algorithm=partial.state_dict(),
            rng=copy.deepcopy(partial.context.rng.bit_generator.state),
        )
        if state["interactions"] == 5:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train_online(partial, TinyEnvironment(), cfg, None, stop)
    resumed = CountingAlgorithm(context(mode))
    resumed.load_state_dict(checkpoint["algorithm"])
    resumed.context.rng.bit_generator.state = checkpoint["rng"]
    final = train_online(resumed, TinyEnvironment(), cfg, checkpoint["state"], lambda *_: None)
    assert final["updates"] == state_full["updates"]
    assert final["interactions"] == 9
    for expected, actual in zip(full.history, resumed.history, strict=True):
        np.testing.assert_array_equal(expected["actions"], actual["actions"])
        np.testing.assert_array_equal(
            expected["observations"]["observation.state"],
            actual["observations"]["observation.state"],
        )
    if mode == "on_policy":
        assert [len(batch["actions"]) for batch in resumed.history] == [4, 4, 1]
        first = resumed.history[0]
        assert first["truncated"][2] and not first["terminated"].any()
        assert (
            first["next_observations"]["observation.state"][2, 0]
            != first["observations"]["observation.state"][3, 0]
        )


def test_offline_reference_reduces_loss_and_restores(tmp_path):
    x = np.linspace(-1, 1, 100, dtype=np.float32).reshape(-1, 1)
    path = tmp_path / "data.npz"
    np.savez(path, **{"observation.state": x, "action": 2 * x + 0.3})
    dataset = NpzDataset(path)
    ctx = AlgorithmContext(
        1,
        {"action_scale": 1, "learning_rate": 0.1},
        TinyEnvironment.spec,
        np.random.default_rng(1),
    )
    algorithm = LinearBC(ctx)
    losses = []
    train_offline(
        algorithm,
        dataset,
        {"updates": 80, "batch_size": 32},
        None,
        lambda state, metrics: losses.append(metrics["loss"]),
    )
    assert losses[-1] < losses[0] * 0.01
    other = LinearBC(ctx)
    other.load_state_dict(algorithm.state_dict())
    np.testing.assert_array_equal(
        other.act({"observation.state": x[0]}, deterministic=True).action,
        algorithm.act({"observation.state": x[0]}, deterministic=True).action,
    )


def test_replay_owns_observations():
    from lerobot.experiments import Transition

    obs = {"observation.state": np.array([1.0])}
    buffer = ReplayBuffer(2)
    buffer.add(Transition(obs, np.array([0.0]), 0, obs, False, False))
    obs["observation.state"][0] = 100
    assert buffer.items[0].observation["observation.state"][0] == 1


def test_lerobot_images_match_environment_convention():
    from lerobot.experiments.data import lerobot_observation

    image = np.zeros((3, 8, 9), dtype=np.float32)
    image[0] = 1.0
    converted = lerobot_observation("observation.images.front", image)
    assert converted.shape == (8, 9, 3) and converted.dtype == np.uint8
    assert (converted[:, :, 0] == 255).all() and (converted[:, :, 1:] == 0).all()
