#!/usr/bin/env python

"""Analyze and trim long static prefixes from a LeRobot v3 dataset.

The source dataset is never modified. Rewriting creates a new dataset, resets
episode-relative timestamps, and preserves episode metadata.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from lerobot.datasets.trim import build_trim_plan, rewrite_dataset

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Source LeRobot dataset root.")
    parser.add_argument("--repo-id", default=None, help="Repo id used to open the local source dataset.")
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="New dataset root. Omit for analysis only."
    )
    parser.add_argument("--report-dir", type=Path, default=None)
    parser.add_argument(
        "--motion-threshold",
        type=float,
        default=0.01,
        help="A frame moves when max(abs(action - initial_action)) exceeds this value.",
    )
    parser.add_argument(
        "--min-moving-frames",
        type=int,
        default=5,
        help="Required consecutive moving frames before movement is accepted.",
    )
    parser.add_argument(
        "--keep-static-seconds",
        type=float,
        default=1.0,
        help="Static context retained immediately before the first sustained movement.",
    )
    parser.add_argument("--motion-feature", default="action", help="Numeric frame feature used to detect movement.")
    parser.add_argument("--dimensions", type=int, nargs="+", help="Zero-based feature indices; defaults to all.")
    parser.add_argument("--output-repo-id", default=None)
    parser.add_argument("--vcodec", default="h264")
    parser.add_argument("--image-writer-threads", type=int, default=4)
    parser.add_argument("--analysis-only", action="store_true")
    return parser.parse_args()


def write_analysis(
    plan: pd.DataFrame,
    *,
    report_dir: Path,
    source: Path,
    fps: int,
    motion_threshold: float,
    min_moving_frames: int,
    keep_static_seconds: float,
    destination: Path | None,
    motion_feature: str,
    dimensions: list[int] | None,
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    plan.to_csv(report_dir / "episode_trim_plan.csv", index=False)
    summary = {
        "motion_feature": motion_feature,
        "dimensions": dimensions,
        "source": str(source.resolve()),
        "fps": fps,
        "episodes": int(len(plan)),
        "original_frames": int(plan["original_frames"].sum()),
        "trimmed_frames": int(plan["trim_frames"].sum()),
        "output_frames": int(plan["output_frames"].sum()),
        "trimmed_seconds": float(plan["trim_seconds"].sum()),
        "median_initial_static_seconds": float(plan["initial_static_seconds"].median()),
        "mean_initial_static_seconds": float(plan["initial_static_seconds"].mean()),
        "max_initial_static_seconds": float(plan["initial_static_seconds"].max()),
        "episodes_over_5_seconds_static": int((plan["initial_static_seconds"] > 5.0).sum()),
        "motion_threshold": motion_threshold,
        "min_moving_frames": min_moving_frames,
        "keep_static_seconds": keep_static_seconds,
        "destination": str(destination.resolve()) if destination is not None else None,
    }
    (report_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logging.info("Trim analysis: %s", json.dumps(summary, ensure_ascii=False))


def main() -> None:
    args = parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    source_root = args.source.expanduser().resolve()
    if not (source_root / "meta/info.json").is_file():
        raise ValueError(f"Missing local dataset metadata under {source_root}")
    repo_id = args.repo_id or f"local/{source_root.name}"
    dataset = LeRobotDataset(repo_id, root=source_root, download_videos=False)
    plan = build_trim_plan(
        dataset,
        motion_feature=args.motion_feature,
        dimensions=args.dimensions,
        motion_threshold=args.motion_threshold,
        min_moving_frames=args.min_moving_frames,
        keep_static_seconds=args.keep_static_seconds,
    )

    report_dir = args.report_dir
    if report_dir is None:
        report_dir = (
            args.output_dir.with_name(f"{args.output_dir.name}_trim_report")
            if args.output_dir is not None
            else Path("outputs/dataset_trim") / source_root.name
        )
    if report_dir.resolve().is_relative_to(source_root):
        raise ValueError("Report directory must be outside the source dataset.")
    write_analysis(
        motion_feature=args.motion_feature,
        dimensions=args.dimensions,
        plan=plan,
        report_dir=report_dir,
        source=source_root,
        fps=dataset.fps,
        motion_threshold=args.motion_threshold,
        min_moving_frames=args.min_moving_frames,
        keep_static_seconds=args.keep_static_seconds,
        destination=None if args.analysis_only else args.output_dir,
    )

    if args.analysis_only or args.output_dir is None:
        return
    output_repo_id = args.output_repo_id or f"{source_root.name}_trimmed"
    rewrite_dataset(
        dataset,
        destination=args.output_dir.expanduser().resolve(),
        output_repo_id=output_repo_id,
        plan=plan,
        vcodec=args.vcodec,
        image_writer_threads=args.image_writer_threads,
    )


if __name__ == "__main__":
    main()
