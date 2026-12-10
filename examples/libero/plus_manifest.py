"""Build a reproducible stratified sample from the official LIBERO-Plus catalog."""

import argparse
import hashlib
import json
from pathlib import Path

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def _select_variants(catalog, strata):
    selected = {}
    for row in catalog:
        key = tuple(row[field] for field in strata)
        fingerprint = hashlib.sha256(f"{row['suite']}/{row['name']}".encode()).hexdigest()
        if key not in selected or fingerprint < selected[key][0]:
            selected[key] = (fingerprint, row)
    return [selected[key][1] for key in sorted(selected, key=lambda parts: tuple(map(str, parts)))]


def _base_task(name, candidates):
    matches = [base for base in candidates if name.casefold().startswith(base.casefold() + "_")]
    if not matches:
        raise ValueError(f"No original LIBERO task matches {name}")
    return max(matches, key=len)


def build_manifest(classification, base_bddl_dir=None):
    catalog = []
    base_names = (
        {suite: [path.stem for path in (base_bddl_dir / suite).glob("*.bddl")] for suite in SUITES}
        if base_bddl_dir is not None else None
    )
    for suite in SUITES:
        for item in classification[suite]:
            row = {
                "suite": suite, "official_id": item["id"], "name": item["name"],
                "category": item["category"], "difficulty": item["difficulty_level"],
            }
            if base_names is not None:
                row["base_task"] = _base_task(row["name"], base_names[suite])
            catalog.append(row)
    sample = _select_variants(catalog, ("suite", "category", "difficulty"))
    if base_names is None:
        return {"catalog": catalog, "sample": sample}

    covered = _select_variants(catalog, ("suite", "base_task", "category"))
    variants = {(row["suite"], row["name"]): row for row in (*sample, *covered)}
    sampled = {(row["suite"], row["name"]) for row in sample}
    return {
        "catalog": catalog,
        "sample": [
            {**row, "official_stratum": key in sampled} for key, row in variants.items()
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("classification", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--base-bddl-dir", type=Path,
        help="Pinned original LIBERO BDDL directory. Adds task-by-perturbation coverage to the sample.",
    )
    parser.add_argument("--all-variants", action="store_true", help="Schedule the entire official catalog.")
    args = parser.parse_args()
    manifest = build_manifest(json.loads(args.classification.read_text()), args.base_bddl_dir)
    if args.all_variants:
        strata = {
            (row["suite"], row["name"])
            for row in manifest["sample"] if row.get("official_stratum", True)
        }
        manifest["sample"] = [
            {**row, "official_stratum": (row["suite"], row["name"]) in strata}
            for row in manifest["catalog"]
        ]
    args.output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(manifest['catalog'])} classified variants, {len(manifest['sample'])} sampled variants")


if __name__ == "__main__":
    main()
