"""Summarize locked normal and paired-fault results for the four original suites."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

PRIOR_PASSED = {
    "libero_spatial": {5, 8},
    "libero_object": set(range(10)),
    "libero_goal": {0, 1, 2, 4, 6, 7, 8, 9},
    "libero_10": {0, 5, 7},
}


def load(path):
    if not path.exists():
        return []
    # Workers write one complete row at a time, with an ending newline.
    return [json.loads(line) for line in path.read_text().splitlines(keepends=True) if line.endswith("\n")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    totals = Counter()
    print("| Suite | Normal result by task ID 0–9 | At gate |")
    print("| --- | --- | ---: |")
    for suite, previous in PRIOR_PASSED.items():
        outcomes = []
        passed = 0
        for task_id in range(10):
            rows = load(args.root / "normal" / f"{suite}-{task_id}.jsonl")
            count = sum(row["success"] for row in rows)
            gate = 9 if task_id in previous else 8
            passed += len(rows) == 10 and count >= gate
            outcomes.append(f"{count}/{len(rows)}" if rows else "pending")
            totals.update(cases=len(rows), successes=count, tasks_at_90=len(rows) == 10 and count >= 9)
        totals.update(tasks_at_gate=passed)
        print(f"| {suite} | {' · '.join(outcomes)} | {passed} |")
    print(f"\nNormal totals {dict(totals)}\n")
    print("| Suite / task | Mode | Fault | Attempts | Generated | Control successes | Recovered | Clean alarms |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    failures = Counter()
    for path in sorted((args.root / "recovery").glob("*.jsonl")):
        rows = load(path)
        if not rows:
            continue
        by_fault = defaultdict(list)
        for row in rows:
            by_fault[row["fault"]].append(row)
            if not row["fault_generated"]:
                failures[row.get("reason", "unknown")] += 1
        for fault, group in sorted(by_fault.items()):
            first = group[0]
            counts = [sum(bool(row.get(key)) for row in group)
                      for key in ("fault_generated", "control_success", "expert_success", "clean_trigger")]
            count_cells = " | ".join(map(str, counts))
            mode = "auto" if first["auto"] else "fixed"
            print(f"| {first['suite']} / {first['task_id']} | {mode} | {fault} | {len(group)} | {count_cells} |")
    print(f"\nFault generation failures {dict(failures)}")


if __name__ == "__main__":
    main()
