"""Aggregate a complete LIBERO-Plus sweep, including failed loads."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def _key(row):
    return row["suite"], row["name"]


def _counts(rows):
    total = len(rows)
    success = sum(row["success"] for row in rows)
    return {
        "total": total,
        "loaded": sum(row["loaded"] for row in rows),
        "success": success,
        "rate": success / total if total else None,
    }


def summarize(manifest, results):
    sample = {_key(row): row for row in manifest["sample"]}
    observed = {}
    for row in results:
        key = _key(row)
        if key not in sample or key in observed:
            raise ValueError(f"Unexpected or duplicate variant: {key}")
        observed[key] = {**row, **sample[key]}
    missing = sample.keys() - observed.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} variants, including {min(missing)}")

    rows = list(observed.values())
    strata = [row for row in rows if row.get("official_stratum", True)]
    report = {"overall": _counts(rows), "official_strata": _counts(strata)}
    for fields in (("suite",), ("category",), ("category", "difficulty"), ("suite", "base_task")):
        groups = defaultdict(list)
        for row in rows:
            if all(field in row for field in fields):
                groups[tuple(row[field] for field in fields)].append(row)
        report["_by_".join(fields)] = [
            {**dict(zip(fields, key, strict=True)), **_counts(group)}
            for key, group in sorted(groups.items(), key=lambda item: tuple(map(str, item[0])))
        ]
    report["failure_stages"] = dict(
        Counter(row.get("stage", "load_or_step_error") for row in rows if not row["success"])
    )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    rows = [json.loads(line) for path in args.results for line in path.read_text().splitlines() if line.strip()]
    print(json.dumps(summarize(manifest, rows), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
