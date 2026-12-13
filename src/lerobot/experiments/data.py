"""Canonical batch layout, bounded replay, and dataset adapters."""

import copy
from pathlib import Path

import numpy as np

from .api import Transition


def collate(transitions: list[Transition]) -> dict:
    if not transitions:
        raise ValueError("Cannot collate an empty batch")
    return {
        "observations": {
            key: np.stack([t.observation[key] for t in transitions]) for key in transitions[0].observation
        },
        "actions": np.stack([t.action for t in transitions]),
        "rewards": np.asarray([t.reward for t in transitions], dtype=np.float32),
        "next_observations": {
            key: np.stack([t.next_observation[key] for t in transitions])
            for key in transitions[0].next_observation
        },
        "terminated": np.asarray([t.terminated for t in transitions], dtype=bool),
        "truncated": np.asarray([t.truncated for t in transitions], dtype=bool),
        "extras": [t.extras for t in transitions],
    }


class ReplayBuffer:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Replay capacity must be positive")
        self.capacity = capacity
        self.items = []
        self.position = 0

    def add(self, transition: Transition):
        transition = copy.deepcopy(transition)
        if len(self.items) < self.capacity:
            self.items.append(transition)
        else:
            self.items[self.position] = transition
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size, rng):
        if not self.items:
            raise ValueError("Replay is empty")
        return collate([self.items[i] for i in rng.integers(len(self.items), size=batch_size)])

    def state_dict(self):
        return {
            "items": self.items,
            "position": self.position,
            "capacity": self.capacity,
        }

    def load_state_dict(self, state):
        if state["capacity"] != self.capacity:
            raise ValueError("Replay capacity differs from checkpoint")
        self.items, self.position = state["items"], state["position"]


class NpzDataset:
    """NPZ uses observation.* and action, with optional next/reward/done columns."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            self.arrays = {key: archive[key].copy() for key in archive.files}
        self.keys = sorted(k for k in self.arrays if k.startswith("observation."))
        if not self.keys or "action" not in self.arrays:
            raise ValueError("Dataset requires observation.* arrays and action")
        self.size = len(self.arrays["action"])
        if not self.size or any(len(value) != self.size for value in self.arrays.values()):
            raise ValueError("Dataset arrays must have equal, nonzero lengths")

    def sample(self, batch_size, rng):
        indices = rng.integers(self.size, size=batch_size)
        result = {
            "observations": {key: self.arrays[key][indices] for key in self.keys},
            "actions": self.arrays["action"][indices],
        }
        for source, target in (
            ("reward", "rewards"),
            ("terminated", "terminated"),
            ("truncated", "truncated"),
        ):
            if source in self.arrays:
                result[target] = self.arrays[source][indices]
        next_keys = [key for key in self.keys if "next." + key in self.arrays]
        if next_keys:
            result["next_observations"] = {key: self.arrays["next." + key][indices] for key in next_keys}
        return result


class LeRobotDatasetAdapter:
    """Local LeRobot observations/actions. Transition algorithms require explicit next columns.

    Never synthesize next states across episode boundaries or pretend demonstrations
    contain rewards/done flags that were not recorded.
    """

    def __init__(self, root, repo_id):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.dataset = LeRobotDataset(repo_id, root=Path(root))
        self.keys = sorted(k for k in self.dataset.features if k.startswith("observation."))
        if not len(self.dataset):
            raise ValueError("Dataset is empty")

    def sample(self, batch_size, rng):
        rows = [self.dataset[int(i)] for i in rng.integers(len(self.dataset), size=batch_size)]
        result = {
            "observations": {
                key: np.stack([lerobot_observation(key, row[key]) for row in rows]) for key in self.keys
            },
            "actions": np.stack([np.asarray(row["action"]) for row in rows]),
        }
        for key, target in (
            ("next.reward", "rewards"),
            ("next.done", "terminated"),
            ("next.truncated", "truncated"),
        ):
            if key in rows[0]:
                result[target] = np.asarray([np.asarray(row[key]).item() for row in rows])
        return result


def lerobot_observation(key, value):
    value = np.asarray(value)
    if key.startswith("observation.images."):
        if value.ndim != 3 or value.shape[0] not in (1, 3, 4):
            raise ValueError("Expected a standard LeRobot CHW image")
        value = np.moveaxis(value, 0, -1)
        if np.issubdtype(value.dtype, np.floating):
            value = np.rint(np.clip(value, 0, 1) * 255).astype(np.uint8)
    return value


def open_dataset(config):
    if config["format"] == "plugin":
        from .plugins import load_factory

        return load_factory(config["factory"])(config.get("parameters", {}))
    if config["format"] == "npz":
        return NpzDataset(config["path"])
    if config["format"] == "lerobot":
        return LeRobotDatasetAdapter(config["path"], config["repo_id"])
    raise ValueError("Dataset format must be npz, lerobot or plugin")


def save_transitions(path, transitions, episode_indices):
    batch = collate(transitions)
    arrays = dict(batch["observations"])
    arrays.update({"next." + key: value for key, value in batch["next_observations"].items()})
    arrays.update(
        action=batch["actions"],
        reward=batch["rewards"],
        terminated=batch["terminated"],
        truncated=batch["truncated"],
        episode_index=np.asarray(episode_indices, dtype=np.int64),
    )
    with Path(path).open("wb") as stream:
        np.savez_compressed(stream, **arrays)
