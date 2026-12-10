"""Execute one expert rollout per stratum in a pinned LIBERO-Plus runtime."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from lerobot.envs.libero import LiberoEnv, _get_suite
from lerobot.envs.libero_expert import LiberoExpert


def run_case(suite, row, *, render=True):
    # Classification IDs are not the zero-based positions in the runtime registry.
    task_id = next(i for i, task in enumerate(suite.tasks) if task.name == row["name"])
    env = LiberoEnv(
        suite, task_id, row["suite"], autoreset=False, plus=True,
        num_steps_wait=30, episode_length=700 if row["suite"] == "libero_10" else 600,
        camera_obs=render,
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
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("require 0 <= --shard < --shards")
    manifest = json.loads(args.manifest.read_text())
    with redirect_stdout(sys.stderr):
        suites = {name: _get_suite(name) for name in sorted({row["suite"] for row in manifest["sample"]})}
    for row in manifest["sample"][args.shard::args.shards]:
        try:
            with redirect_stdout(sys.stderr):
                result = run_case(suites[row["suite"]], row, render=not args.physics_only)
        except Exception as exc:
            result = {"loaded": False, "success": False, "error": str(exc) or type(exc).__name__}
        print(json.dumps({**row, **result}), flush=True)


if __name__ == "__main__":
    main()
