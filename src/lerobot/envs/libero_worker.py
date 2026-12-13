"""Private subprocess boundary for isolated LIBERO installations."""

import os
import pickle
import subprocess
import sys
from functools import partial

import gymnasium as gym


class Worker:
    def __init__(self, python, config_dir=None):
        # EGL is Linux-specific; use native CGL on macOS and GLFW elsewhere.
        default_gl = {"darwin": "cgl", "linux": "egl"}.get(sys.platform, "glfw")
        environment = {**os.environ, "MUJOCO_GL": os.environ.get("MUJOCO_GL", default_gl)}
        if config_dir is not None:
            environment["LIBERO_CONFIG_PATH"] = config_dir
        self.process = subprocess.Popen(
            [python, "-m", "lerobot.envs.libero_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=environment,
        )

    def call(self, command, **kwargs):
        try:
            pickle.dump((command, kwargs), self.process.stdin)
            self.process.stdin.flush()
            ok, value = pickle.load(self.process.stdout)
        except (EOFError, BrokenPipeError) as exc:
            raise RuntimeError("LIBERO worker exited; see its stderr") from exc
        if not ok:
            raise RuntimeError(value)
        return value

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()


class RemoteLibero(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, python, config_dir=None, **kwargs):
        self.worker = Worker(python, config_dir)
        try:
            self.observation_space, self.action_space, self.task, self.task_description, self._max_episode_steps = (
                self.worker.call("open", **kwargs)
            )
        except BaseException:
            self.worker.close()
            raise
        self.render_mode = kwargs.get("render_mode", "rgb_array")

    def reset(self, *, seed=None, options=None):
        return self.worker.call("reset", seed=seed, options=options)

    def step(self, action):
        return self.worker.call("step", action=action)

    def render(self):
        return self.worker.call("render")

    def expert_action(self):
        """Compute an expert action in the worker without advancing physics."""
        return self.worker.call("expert_action")

    def begin_expert_takeover(self):
        """Replan at the current simulator state without stepping or resetting."""
        self.worker.call("begin_expert_takeover")

    def sim_state(self):
        return self.worker.call("sim_state")

    def close(self):
        self.worker.close()


def create_remote_libero_envs(cfg, n_envs, env_cls):
    worker = Worker(cfg.worker_python, cfg.worker_config_dir)
    try:
        catalog = worker.call("catalog", suites=cfg.task, task_ids=cfg.task_ids)
    finally:
        worker.close()
    return {
        suite: {
            task_id: env_cls([
                partial(
                    RemoteLibero, cfg.worker_python, cfg.worker_config_dir, suite=suite, task_id=task_id,
                    episode_index=episode, n_envs=n_envs, camera_name=cfg.camera_name,
                    init_states=cfg.init_states, control_mode=cfg.control_mode,
                    episode_length=cfg.episode_length, obs_type=cfg.obs_type,
                    render_mode=cfg.render_mode, observation_width=cfg.observation_width,
                    observation_height=cfg.observation_height, camera_name_mapping=cfg.camera_name_mapping,
                    autoreset=cfg.autoreset, plus=cfg.type == "libero_plus",
                    num_steps_wait=30 if cfg.type == "libero_plus" else 10,
                )
                for episode in range(n_envs)
            ])
            for task_id in task_ids
        }
        for suite, task_ids in catalog.items()
    }


def main():
    import traceback

    # Libraries can print setup diagnostics to stdout, which is reserved for IPC.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    env = expert = last_action = None
    try:
        from lerobot.envs.libero import LiberoEnv, _get_suite, _select_task_ids

        while True:
            try:
                command, kwargs = pickle.load(sys.stdin.buffer)
            except EOFError:
                break
            try:
                if command == "catalog":
                    result = {
                        suite: _select_task_ids(len(_get_suite(suite).tasks), kwargs["task_ids"])
                        for suite in (name.strip() for name in kwargs["suites"].split(","))
                    }
                elif command == "open":
                    suite = kwargs.pop("suite")
                    env = LiberoEnv(task_suite=_get_suite(suite), task_suite_name=suite, **kwargs)
                    result = (
                        env.observation_space, env.action_space, env.task, env.task_description,
                        env._max_episode_steps,
                    )
                elif env is not None and command == "begin_expert_takeover":
                    if env.autoreset or env._needs_reset or last_action is None:
                        raise ValueError("Takeover requires an active explicit-reset episode with an executed action")
                    from lerobot.envs.libero_expert import LiberoExpert

                    expert = LiberoExpert(env, previous_action=last_action)
                    result = None
                elif env is not None and command == "expert_action":
                    if env.autoreset:
                        raise ValueError("Expert commands require explicit resets")
                    if expert is None:
                        from lerobot.envs.libero_expert import LiberoExpert

                        expert = LiberoExpert(env)
                    action = expert.action()
                    result = action, expert.stage, expert.failure
                elif env is not None and command == "sim_state":
                    result = env._env.get_sim_state()
                elif env is not None and command in {"reset", "step", "render"}:
                    if command == "reset":
                        expert = last_action = None
                    result = getattr(env, command)(**kwargs)
                    if command == "step":
                        last_action = kwargs["action"].copy()
                else:
                    raise ValueError(f"Unexpected LIBERO worker operation {command}")
                response = True, result
            except Exception:
                response = False, traceback.format_exc()
            pickle.dump(response, output)
            output.flush()
    finally:
        if env is not None:
            env.close()
        output.close()


if __name__ == "__main__":
    main()
