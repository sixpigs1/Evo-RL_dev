"""Single-CPU ManiSkill adapter for the existing experiment Environment protocol."""

import copy
import hashlib
import importlib.metadata
from collections.abc import Mapping

import numpy as np

from .maniskill_compat import INITIAL_POSE_REVISION, make_compatible_env
from .storage import digest, restore_rng, rng_state


def _version(*names):
    for name in names:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return "unknown"


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _scalar(value):
    array = _array(value)
    if array.size != 1:
        raise ValueError("ManiSkill adapter requires a single environment, not batched results")
    return array.item()


def _fingerprint(value):
    """Stable numeric tree digest, including full native state for replay verification."""
    if isinstance(value, Mapping):
        return digest({key: _fingerprint(item) for key, item in sorted(value.items())})
    if isinstance(value, (tuple, list)):
        return digest([_fingerprint(item) for item in value])
    array = np.ascontiguousarray(_array(value))
    if array.dtype.hasobject:
        raise TypeError("Unsupported object in ManiSkill snapshot verification")
    return digest(
        {
            "shape": list(array.shape),
            "dtype": array.dtype.str,
            "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        }
    )


class ManiSkillEnvironment:
    """Preserve native control/reward semantics; expose only selected policy observations.

    Snapshot restoration replays this episode from its seeded, reconfigured reset.
    Native get_state_dict alone does not guarantee restoration of every task's
    counters, RNG and controller history. Replay is slower but uses public APIs;
    its resulting native state, observations and transition are verified exactly.
    """

    def __init__(
        self,
        env_id="PickCube-v1",
        *,
        robot_uids="panda",
        control_mode="pd_joint_delta_pos",
        reward_mode="normalized_dense",
        obs_mode="state_dict",
        state_keys=None,
        cameras=None,
        max_episode_steps=50,
        render_backend="auto",
        sim_backend="physx_cpu",
        num_envs=1,
        env_kwargs=None,
    ):
        drawing = env_id in {"DrawTriangle-v1", "DrawSVG-v1"}
        if render_backend == "auto":
            render_backend = "gpu" if drawing else "none"
        if drawing and render_backend in {None, "none"}:
            raise ValueError(
                "ManiSkill drawing tasks require render_backend=gpu to retain rendering resources; "
                "physics remains physx_cpu and state observations do not render camera frames"
            )
        if num_envs != 1 or sim_backend != "physx_cpu":
            raise ValueError("ManiSkill adapter currently supports num_envs=1 and sim_backend=physx_cpu")
        if obs_mode not in {"state_dict", "rgb"}:
            raise ValueError(
                "Use obs_mode=state_dict or rgb with explicit state_keys; flat privileged state is refused"
            )
        if obs_mode == "rgb" and render_backend in {None, "none"}:
            raise ValueError("RGB observations require an enabled ManiSkill render_backend")
        if type(max_episode_steps) is not int or max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive")
        self.state_keys = list(state_keys if state_keys is not None else ["agent.qpos", "agent.qvel"])
        if len(set(self.state_keys)) != len(self.state_keys) or any(
            not isinstance(key, str) or not key for key in self.state_keys
        ):
            raise ValueError("state_keys must be unique nonempty observation paths")
        self.cameras = None if cameras is None else list(cameras)
        if self.cameras is not None and (
            obs_mode != "rgb"
            or len(set(self.cameras)) != len(self.cameras)
            or any(not isinstance(key, str) or not key for key in self.cameras)
        ):
            raise ValueError("cameras must be unique RGB sensor names")
        kwargs = dict(env_kwargs or {})
        reserved = {
            "num_envs",
            "sim_backend",
            "render_backend",
            "obs_mode",
            "robot_uids",
            "control_mode",
            "reward_mode",
            "max_episode_steps",
            "render_mode",
        }
        if reserved & kwargs.keys():
            raise ValueError(f"Set reserved ManiSkill options directly: {sorted(reserved & kwargs.keys())}")
        self.settings = {
            "env_id": env_id,
            "robot_uids": robot_uids,
            "control_mode": control_mode,
            "reward_mode": reward_mode,
            "obs_mode": obs_mode,
            "state_keys": self.state_keys,
            "cameras": self.cameras,
            "max_episode_steps": max_episode_steps,
            "render_backend": render_backend,
            "sim_backend": sim_backend,
            "num_envs": num_envs,
            "env_kwargs": kwargs,
        }
        # Import only when selected: MuJoCo users do not acquire a SAPIEN/Torch dependency.
        try:
            import gymnasium as gym
            import mani_skill.envs  # noqa: F401
            from mani_skill.utils.wrappers.gymnasium import CPUGymWrapper
        except ImportError as exc:
            raise ImportError(
                "Install ManiSkill in its separate runtime; see docs/maniskill_experiments.md"
            ) from exc
        self.env = self._make_native_env(
            gym,
            env_id,
            num_envs=1,
            sim_backend=sim_backend,
            render_backend=render_backend,
            obs_mode=obs_mode,
            robot_uids=robot_uids,
            control_mode=control_mode,
            reward_mode=reward_mode,
            max_episode_steps=max_episode_steps,
            render_mode=None,
            **kwargs,
        )
        try:
            self.env = CPUGymWrapper(self.env, ignore_terminations=False, record_metrics=False)
            space = self.env.action_space
            if not isinstance(space, gym.spaces.Box) or len(space.shape) != 1:
                raise ValueError("ManiSkill adapter requires a 1D Box action space")
            self.low = np.asarray(space.low, np.float32).copy()
            self.high = np.asarray(space.high, np.float32).copy()
            if not np.isfinite([self.low, self.high]).all() or (self.high <= self.low).any():
                raise ValueError("ManiSkill adapter requires finite increasing action bounds")
            self._layout = None
            backend = getattr(self.env.unwrapped, "backend", None)
            self._spec = {
                "backend": "maniskill",
                "settings": copy.deepcopy(self.settings),
                "effective_backend": {
                    "physics": str(getattr(backend, "sim_backend", sim_backend)),
                    "rendering": str(getattr(backend, "render_backend", render_backend)),
                    "data_device": str(getattr(backend, "device", "cpu")),
                },
                "frequencies_hz": {
                    name: getattr(self.env.unwrapped, name, None) for name in ("sim_freq", "control_freq")
                },
                "versions": {
                    "maniskill": _version("mani_skill-nightly", "mani_skill"),
                    "sapien": _version("sapien"),
                    "torch": _version("torch"),
                    "gymnasium": _version("gymnasium"),
                },
                "action_shape": list(space.shape),
                "action_semantics": control_mode,
                "action_bounds": {"low": self.low.tolist(), "high": self.high.tolist()},
                "privileged_state_selected": any(not key.startswith("agent.") for key in self.state_keys),
                "snapshot_strategy": "verified_episode_replay",
                "initial_pose_compatibility": INITIAL_POSE_REVISION,
            }
            observation, _ = self.reset(seed=0)
            self._spec["observations"] = {key: list(value.shape) for key, value in observation.items()}
        except BaseException:
            self.env.close()
            raise

    @property
    def spec(self):
        return copy.deepcopy(self._spec)

    def _make_native_env(self, gym, env_id, **kwargs):
        return make_compatible_env(gym, env_id, **kwargs)

    def _observation(self, raw):
        result, parts = {}, []
        for path in self.state_keys:
            value = raw
            try:
                for key in path.split("."):
                    value = value[key]
            except (KeyError, TypeError) as exc:
                raise ValueError(f"Missing ManiSkill policy state field: {path}") from exc
            array = np.array(_array(value), dtype=np.float32, copy=True).reshape(-1)
            if not np.isfinite(array).all():
                raise ValueError(f"Nonfinite ManiSkill policy state: {path}")
            parts.append(array)
        if parts:
            result["observation.state"] = np.concatenate(parts)
        sensors = raw.get("sensor_data", {})
        names = self.cameras if self.cameras is not None else sorted(sensors)
        for name in names:
            image = sensors.get(name, {}).get("rgb")
            if image is None:
                raise ValueError(f"Missing ManiSkill RGB sensor: {name}")
            image = _array(image)
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(f"Expected HWC uint8 RGB for sensor {name}")
            result["observation.images." + name] = image.copy()
        if not result:
            raise ValueError("No ManiSkill policy observations selected")
        layout = {key: (value.shape, value.dtype.str) for key, value in result.items()}
        if self._layout is not None and layout != self._layout:
            raise ValueError("ManiSkill observation schema changed between steps or resets")
        self._layout = layout
        return result

    def reset(self, *, seed):
        if type(seed) is not int or seed < 0:
            raise ValueError("ManiSkill reset requires a nonnegative integer seed")
        self._reset_rng = rng_state()
        raw, info = self.env.reset(seed=seed, options={"reconfigure": True})
        self._seed, self._actions, self._done = seed, [], False
        self._last_observation = self._observation(raw)
        self._last_result = None
        return copy.deepcopy(self._last_observation), copy.deepcopy(info)

    def step(self, action):
        if self._done:
            raise RuntimeError("Reset ManiSkill before stepping a finished episode")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.low.shape or not np.isfinite(action).all():
            raise ValueError(f"Expected finite ManiSkill action shape {self.low.shape}")
        executed = np.clip(action, self.low, self.high)
        raw, reward, terminated, truncated, info = self.env.step(executed)
        reward = float(_scalar(reward))
        terminated, truncated = bool(_scalar(terminated)), bool(_scalar(truncated))
        if not np.isfinite(reward):
            raise ValueError("Nonfinite ManiSkill reward")
        info = copy.deepcopy(info)
        info["is_success"] = bool(_scalar(info.get("success", False)))
        info["executed_action"] = executed.copy()
        info["failure_reason"] = (
            "task_failure"
            if bool(_scalar(info.get("fail", False)))
            else "timeout"
            if truncated and not info["is_success"]
            else ""
        )
        self._last_observation = self._observation(raw)
        self._actions.append(executed.copy())
        self._done = terminated or truncated
        self._last_result = (reward, terminated, truncated, info["is_success"], info["failure_reason"])
        return copy.deepcopy(self._last_observation), reward, terminated, truncated, info

    def sample_action(self, rng):
        return rng.uniform(self.low, self.high).astype(np.float32)

    def _current_fingerprint(self):
        return _fingerprint(
            {
                "physics": self.env.unwrapped.get_state_dict(),
                "observation": self._last_observation,
                "result": self._last_result if self._last_result is not None else [],
            }
        )

    def state_dict(self):
        return {
            "schema_version": 1,
            "spec": self.spec,
            "seed": self._seed,
            "reset_rng": copy.deepcopy(self._reset_rng),
            "actions": copy.deepcopy(self._actions),
            "fingerprint": self._current_fingerprint(),
        }

    def load_state_dict(self, state):
        if state.get("schema_version") != 1 or state.get("spec") != self.spec:
            raise ValueError("ManiSkill snapshot environment/version differs")
        previous_rng = rng_state()
        try:
            restore_rng(state["reset_rng"])
            self.reset(seed=state["seed"])
            for action in state["actions"]:
                self.step(action)
            if self._current_fingerprint() != state["fingerprint"]:
                raise ValueError(
                    "ManiSkill episode replay differs; exact resume is unavailable for this task/runtime"
                )
        finally:
            # Reconstructing the environment must not advance the algorithm's global RNG.
            restore_rng(previous_rng)

    def close(self):
        self.env.close()


def make_maniskill(parameters):
    return ManiSkillEnvironment(**parameters)
