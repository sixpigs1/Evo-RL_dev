"""Execute one expert rollout per stratum in a pinned LIBERO-Plus runtime."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from lerobot.envs.libero import LiberoEnv, _get_suite
from lerobot.envs.libero_expert import LiberoExpert


def run_case(suite, row, *, render=True, task_id=None, cached_init_states=None):
    # Classification IDs are not the zero-based positions in the runtime registry.
    if task_id is None:
        task_id = next(i for i, task in enumerate(suite.tasks) if task.name == row["name"])
    env = LiberoEnv(
        suite, task_id, row["suite"], autoreset=False, plus=True,
        num_steps_wait=30, episode_length=700 if row["suite"] == "libero_10" else 600,
        camera_obs=render, cached_init_states=cached_init_states,
    )
    try:
        if not render and getattr(env._env, "noise", 0):
            # The pinned Plus wrapper applies postprocessing to agentview_image.
            # The state expert consumes no images in this mode.
            env._env.noise = 0
        env.reset(seed=10000, options={"init_state_index": 0})
        expert = LiberoExpert(env)
        while True:
            _, _, terminated, truncated, info = env.step(expert.action())
            if terminated or truncated or expert.failure:
                return {
                    "task_id": task_id, "loaded": True, "steps": env._elapsed,
                    "success": bool(info["is_success"]), "stage": expert.stage,
                    "reason": info.get("termination_reason", expert.failure),
                    "rendered": render,
                }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--physics-only", action="store_true", help="Skip rendering and image noise for the state expert.")
    parser.add_argument("--state-cache", type=Path, help="Official first states prepared by plus_state_cache.py.")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("require 0 <= --shard < --shards")
    manifest = json.loads(args.manifest.read_text())
    sample = manifest["sample"][args.shard::args.shards]
    if args.state_cache is None:
        with redirect_stdout(sys.stderr):
            suites = {name: _get_suite(name) for name in sorted({row["suite"] for row in sample})}
        run_sample(sample, suites, render=not args.physics_only)
    else:
        with np.load(args.state_cache, allow_pickle=False) as archive:
            tasks = {(r["suite"], r["task"]["name"]): r for r in json.loads(archive["metadata"].item())}
            run_sample(sample, {}, render=not args.physics_only, archive=archive, tasks=tasks)


def run_sample(sample, suites, *, render, archive=None, tasks=None):
    for row in sample:
        try:
            with redirect_stdout(sys.stderr):
                if archive is None:
                    result = run_case(suites[row["suite"]], row, render=render)
                else:
                    cached = tasks[row["suite"], row["name"]]
                    task = SimpleNamespace(**cached["task"])
                    suite = SimpleNamespace(get_task=lambda _: task)
                    result = run_case(
                        suite, row, render=render, task_id=cached["index"],
                        cached_init_states=archive[cached["member"]],
                    )
        except Exception as exc:
            result = {"loaded": False, "success": False, "error": str(exc) or type(exc).__name__}
        print(json.dumps({**row, **result}), flush=True)


if __name__ == "__main__":
    main()
