"""Cache the first official initial state for each Plus variant in a manifest."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import numpy as np

from lerobot.envs.libero import _get_suite, get_plus_init_states


def prepare_cache(rows, output):
    arrays = {}
    metadata = []
    for suite_name in sorted({row["suite"] for row in rows}):
        suite = _get_suite(suite_name)
        ids = {task.name: index for index, task in enumerate(suite.tasks)}
        for row in rows:
            if row["suite"] != suite_name:
                continue
            index = ids[row["name"]]
            task = suite.get_task(index)
            states = get_plus_init_states(suite, index)
            if len(states) == 0:
                raise ValueError(f"No official state for {task.name}")
            member = f"state_{len(metadata)}"
            arrays[member] = np.array(states[:1], copy=True)
            metadata.append({
                "suite": suite_name, "index": index, "member": member,
                "task": {
                    "name": task.name, "language": task.language,
                    "problem_folder": task.problem_folder, "bddl_file": task.bddl_file,
                },
            })
    np.savez(output, metadata=json.dumps(metadata), **arrays)
    return len(metadata)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text())["sample"]
    with redirect_stdout(sys.stderr):
        count = prepare_cache(rows, args.output)
    print(f"Cached {count} official initial states", flush=True)


if __name__ == "__main__":
    main()
