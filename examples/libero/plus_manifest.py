"""Build a reproducible stratified sample from the official LIBERO-Plus catalog."""

import argparse
import hashlib
import json
from pathlib import Path

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def build_manifest(classification):
    catalog = []
    strata = {}
    for suite in SUITES:
        for item in classification[suite]:
            row = {
                "suite": suite, "official_id": item["id"], "name": item["name"],
                "category": item["category"], "difficulty": item["difficulty_level"],
            }
            catalog.append(row)
            key = suite, row["category"], row["difficulty"]
            fingerprint = hashlib.sha256(f"{suite}/{row['name']}".encode()).hexdigest()
            if key not in strata or fingerprint < strata[key][0]:
                strata[key] = (fingerprint, row)
    return {"catalog": catalog, "sample": [strata[key][1] for key in sorted(strata, key=lambda key: (key[0], str(key[1]), str(key[2])))]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("classification", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = build_manifest(json.loads(args.classification.read_text()))
    args.output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(manifest['catalog'])} classified variants, {len(manifest['sample'])} strata")


if __name__ == "__main__":
    main()
