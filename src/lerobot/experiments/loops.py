"""Offline, off-policy and on-policy loops. Algorithms own all loss calculations."""

import copy
from collections.abc import Callable

import numpy as np

from .api import AlgorithmMode, PolicyAction, Transition
from .data import ReplayBuffer, collate


def action_output(algorithm, observation, deterministic=False):
    output = algorithm.act(observation, deterministic=deterministic)
    if not isinstance(output, PolicyAction):
        raise TypeError("Algorithm.act must return PolicyAction")
    action = np.asarray(output.action, dtype=np.float32)
    if action.ndim != 1 or not np.isfinite(action).all():
        raise ValueError("Policy action must be a finite one-dimensional array")
    return PolicyAction(action, copy.deepcopy(output.extras))


def finite_metrics(metrics):
    result = {key: float(value) for key, value in metrics.items()}
    if not all(np.isfinite(value) for value in result.values()):
        raise ValueError("Algorithm returned nonfinite metrics")
    return result


def train_offline(algorithm, dataset, config, state, on_step: Callable):
    if algorithm.mode != AlgorithmMode.OFFLINE:
        raise ValueError("Offline loop requires an offline algorithm")
    state = dict(state or {"updates": 0, "interactions": 0})
    if "dataset_state" in state:
        if not callable(getattr(dataset, "load_state_dict", None)):
            raise ValueError("Stateful dataset checkpoint requires load_state_dict")
        dataset.load_state_dict(state["dataset_state"])
    while state["updates"] < config["updates"]:
        batch = dataset.sample(config["batch_size"], algorithm.context.rng)
        metrics = finite_metrics(algorithm.update(batch))
        state["updates"] += 1
        if callable(getattr(dataset, "state_dict", None)):
            if not callable(getattr(dataset, "load_state_dict", None)):
                raise ValueError("Stateful datasets require both state_dict and load_state_dict")
            state["dataset_state"] = dataset.state_dict()
        on_step(state, metrics)
    return state


def train_online(algorithm, env, config, state, on_step: Callable):
    """Replay batches for off-policy; contiguous, consumed-once rollouts for on-policy.

    Checkpoints include environment and current observation. A truncated transition
    retains its actual terminal observation, before reset. Plugins decide bootstrap
    semantics; termination and truncation are never collapsed.
    """
    if algorithm.mode not in (AlgorithmMode.OFF_POLICY, AlgorithmMode.ON_POLICY):
        raise ValueError("Online loop requires an off_policy or on_policy algorithm")
    rng = algorithm.context.rng
    buffer = ReplayBuffer(config.get("capacity", 10000))
    if state:
        state = dict(state)
        env.load_state_dict(state["environment"])
        if "replay" in state:
            buffer.load_state_dict(state["replay"])
    else:
        observation, _ = env.reset(seed=algorithm.context.seed)
        algorithm.reset()
        state = {
            "updates": 0,
            "interactions": 0,
            "episodes": 0,
            "observation": observation,
            "rollout": [],
        }
    while state["interactions"] < config["steps"]:
        observation = copy.deepcopy(state["observation"])
        warmup = algorithm.mode == AlgorithmMode.OFF_POLICY and state["interactions"] < config.get(
            "warmup_steps", 0
        )
        output = PolicyAction(env.sample_action(rng)) if warmup else action_output(algorithm, observation)
        next_observation, reward, terminated, truncated, info = env.step(output.action)
        executed = np.asarray(info.get("executed_action", output.action), dtype=np.float32)
        if (
            executed.shape != output.action.shape
            or not np.isfinite(executed).all()
            or not np.isfinite(reward)
        ):
            raise ValueError("Environment returned invalid executed action or reward")
        # On-policy likelihoods are valid only for the action the policy sampled.
        if algorithm.mode == AlgorithmMode.ON_POLICY and not np.array_equal(executed, output.action):
            raise ValueError(
                "On-policy action was modified; adapt the distribution before collecting likelihoods"
            )
        transition = Transition(
            observation,
            executed.copy(),
            float(reward),
            copy.deepcopy(next_observation),
            bool(terminated),
            bool(truncated),
            output.extras,
        )
        state["interactions"] += 1
        metrics = {}
        if algorithm.mode == AlgorithmMode.OFF_POLICY:
            buffer.add(transition)
            if len(buffer.items) >= config.get("learning_starts", config["batch_size"]):
                for _ in range(config.get("updates_per_step", 1)):
                    metrics = finite_metrics(algorithm.update(buffer.sample(config["batch_size"], rng)))
                    state["updates"] += 1
        else:
            state["rollout"].append(transition)
            if len(state["rollout"]) >= config["rollout_steps"] or state["interactions"] == config["steps"]:
                metrics = finite_metrics(algorithm.update(collate(state["rollout"])))
                state["updates"] += 1
                state["rollout"] = []
        if terminated or truncated:
            state["episodes"] += 1
            next_observation, _ = env.reset(seed=algorithm.context.seed + state["episodes"])
            algorithm.reset()
        state["observation"] = copy.deepcopy(next_observation)
        state["environment"] = env.state_dict()
        if algorithm.mode == AlgorithmMode.OFF_POLICY:
            state["replay"] = buffer.state_dict()
        on_step(state, metrics)
    return state
