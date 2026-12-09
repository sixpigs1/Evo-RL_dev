"""Run and report one row per LIBERO expert episode."""

import argparse
from contextlib import redirect_stdout
import sys
import json
import time
import traceback

import numpy as np

from lerobot.envs.libero import LiberoEnv, _get_suite
from lerobot.envs.libero_expert import SUPPORTED_SUITES, LiberoExpert


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=SUPPORTED_SUITES)
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--acceptance", action="store_true")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        suite = _get_suite(args.suite)
    task_ids = range(len(suite.tasks)) if args.task_id is None else [args.task_id]
    for task_id in task_ids:
        with redirect_stdout(sys.stderr):
            env = LiberoEnv(suite, task_id, args.suite, autoreset=False, camera_obs=False)
        try:
            held_out = np.random.default_rng(40809 + task_id).permutation(len(env._init_states))[:10].tolist()
            if len(held_out) != 10 or len(env._init_states) <= 10:
                raise ValueError(f"Insufficient official states for {args.suite}/{task_id}")
            indices = held_out if args.acceptance else [min(set(range(len(env._init_states))) - set(held_out))]
            for index in indices:
                row = dict(suite=args.suite, task_id=task_id, task=env.task, init_state_index=index)
                start = time.monotonic()
                try:
                    env.reset(seed=index, options={"init_state_index": index})
                    expert = LiberoExpert(env)
                    done = False
                    while not done:
                        _, _, terminated, truncated, info = env.step(expert.action())
                        done = terminated or truncated or expert.failure is not None
                    row.update(success=bool(info["is_success"]), steps=env._elapsed, stage=expert.stage,
                               reason=info.get("termination_reason", expert.failure))
                except Exception as exc:
                    row.update(success=False, reason=str(exc))
                    traceback.print_exc()
                print(json.dumps(dict(row, seconds=round(time.monotonic() - start, 2))), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
