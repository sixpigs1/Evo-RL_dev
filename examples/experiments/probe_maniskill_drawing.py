"""Reproduce drawing scene creation without Evo-RL or a motion planner.

Each case has its own process: a native crash must not hide the other task's
result. This probe does not change a task, renderer setting, or package version.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

CHILD = """
import resource
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
import gymnasium as gym
import mani_skill.envs

environments = []
try:
    for index in range(INSTANCES):
        print(f"create {index + 1}", flush=True)
        env = gym.make(TASK, robot_uids="panda_stick", control_mode="pd_joint_pos",
                       sim_backend="physx_cpu", render_backend="none", num_envs=1,
                       obs_mode="state_dict", reward_mode="sparse", render_mode=None)
        environments.append(env)
        for reset in range(2):
            print(f"reconfigure {index + 1}.{reset + 1}", flush=True)
            env.reset(seed=0, options={"reconfigure": True})
        print(f"ready {index + 1}", flush=True)
finally:
    for env in reversed(environments):
        env.close()
print("closed", flush=True)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for task in ("DrawTriangle-v1", "DrawSVG-v1"):
        for instances in (1, 2):
            code = f"TASK = {task!r}\nINSTANCES = {instances}\n" + CHILD
            log = args.output / f"{task}-{instances}.log"
            row = {"task": task, "instances": instances, "reconfigures": 2, "log": str(log)}
            with log.open("w") as output:
                try:
                    process = subprocess.run(
                        [sys.executable, "-X", "faulthandler", "-u", "-c", code],
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                        timeout=180,
                    )
                    row["returncode"] = process.returncode
                except subprocess.TimeoutExpired:
                    row["timeout"] = True
            results.append(row)
            (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
