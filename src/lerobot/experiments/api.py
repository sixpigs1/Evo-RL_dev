"""Small, framework-independent contracts for research algorithms."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

import numpy as np

Observation = Mapping[str, np.ndarray]
Batch = Mapping[str, Any]


class AlgorithmMode(str, Enum):
    OFFLINE = "offline"
    OFF_POLICY = "off_policy"
    ON_POLICY = "on_policy"
    INFERENCE = "inference"


class Environment(Protocol):
    """Single environment. Snapshot support is required for exact online resume."""

    @property
    def spec(self) -> Mapping[str, Any]: ...

    def reset(self, *, seed: int) -> tuple[Observation, Mapping[str, Any]]: ...

    def step(self, action: np.ndarray) -> tuple[Observation, float, bool, bool, Mapping[str, Any]]: ...

    def sample_action(self, rng: np.random.Generator) -> np.ndarray: ...

    def state_dict(self) -> Mapping[str, Any]: ...

    def load_state_dict(self, state: Mapping[str, Any]) -> None: ...

    def close(self) -> None: ...


@dataclass
class AlgorithmContext:
    seed: int
    parameters: Mapping[str, Any]
    environment_spec: Mapping[str, Any]
    rng: np.random.Generator
    environment: Environment | None = None


@dataclass
class PolicyAction:
    action: np.ndarray
    # Log probabilities / value predictions for on-policy methods belong here.
    extras: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class Transition:
    observation: Observation
    action: np.ndarray
    reward: float
    next_observation: Observation
    terminated: bool
    truncated: bool
    extras: Mapping[str, Any] = field(default_factory=dict)


class Algorithm(ABC):
    """A plugin owns its preprocessing, optimizer and model-specific training logic.

    Factories take one AlgorithmContext. Checkpoint state MUST include optimizer,
    scheduler, private RNG and recurrent state when those are used. act() must not
    update weights, and deterministic=True must select evaluation behavior.
    """

    mode: AlgorithmMode

    def __init__(self, context: AlgorithmContext):
        self.context = context

    def reset(self) -> None:
        """Reset episode-local caches; do not reset learned parameters."""
        return None

    @abstractmethod
    def act(self, observation: Observation, *, deterministic: bool) -> PolicyAction: ...

    @abstractmethod
    def update(self, batch: Batch) -> Mapping[str, float]: ...

    @abstractmethod
    def state_dict(self) -> Mapping[str, Any]: ...

    @abstractmethod
    def load_state_dict(self, state: Mapping[str, Any]) -> None: ...

    def close(self) -> None:
        """Release plugin resources."""
        return None
