"""Run each expert in a separate process and preserve failures and skipped tasks."""

import argparse
import copy
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--task", action="append", help="Run only explicitly selected task ids")
    parser.add_argument("--skip", action="append", default=[], help="Explicit task id to skip")
    parser.add_argument("--skip-reason", default="")
    parser.add_argument("--timeout", type=int, default=1800, help="Seconds per task")
    args = parser.parse_args()
    if args.episodes < 1 or args.timeout < 1 or (args.skip and not args.skip_reason):
        parser.error("Use positive episodes/timeout and document the reason for skipped tasks")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    repo = Path(__file__).resolve().parents[2]
    suite = json.loads((repo / "examples/experiments/maniskill_expert_suite.json").read_text())
    task_ids = {s["environment"]["parameters"]["env_id"] for s in suite["stages"]}
    if not set(args.skip) <= task_ids:
        parser.error("Unknown task in --skip")
    if not set(args.task or []) <= task_ids:
        parser.error("Unknown task in --task")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for stage in suite["stages"]:
        task = stage["environment"]["parameters"]["env_id"]
        if args.task and task not in args.task:
            continue
        row = {"stage": stage["id"], "task": task, "requested_episodes": args.episodes}
        if task in args.skip:
            row.update(status="skipped", reason=args.skip_reason, episodes=0)
        else:
            stage = copy.deepcopy(stage)
            stage["episodes"] = args.episodes
            config = {
                "schema_version": 1,
                "seed": 0,
                "name": stage["id"],
                "working_dir": str(repo),
                "stages": [stage],
            }
            path = output / f"{stage['id']}.json"
            path.write_text(json.dumps(config, indent=2) + "\n")
            run = output / stage["id"]
            log = output / f"{stage['id']}.log"
            started = time.monotonic()
            command = [
                sys.executable,
                "-X",
                "faulthandler",
                "-u",
                "-m",
                "lerobot.experiments",
                "--config",
                str(path),
                "--run-dir",
                str(run),
            ]
            print(f"START {task} seeds=0..{args.episodes - 1}", flush=True)
            with log.open("w") as stream:
                try:
                    p = subprocess.run(
                        command,
                        cwd=repo,
                        env={**os.environ, "PYTHONPATH": str(repo / "src")},
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        timeout=args.timeout,
                    )
                    row.update(status="completed" if p.returncode == 0 else "error", returncode=p.returncode)
                except subprocess.TimeoutExpired:
                    row.update(status="timeout")
            row.update(seconds=time.monotonic() - started, log=str(log))
            summary = run / "stages" / stage["id"] / "summary.json"
            if summary.exists():
                s = json.loads(summary.read_text())
                row.update(
                    episodes=s["episodes"],
                    successes=s["successes"],
                    success_rate=s["success_rate"],
                    failures=[e for e in s["per_episode"] if not e["success"]],
                )
            if row["status"] == "completed" and row.get("episodes") != args.episodes:
                row["status"] = "incomplete"
        results.append(row)
        temporary = output / "results.json.tmp"
        temporary.write_text(json.dumps(results, indent=2) + "\n")
        temporary.replace(output / "results.json")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
