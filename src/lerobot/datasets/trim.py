#!/usr/bin/env python

"""Analyze and trim long static prefixes from a LeRobot v3 dataset.

The source dataset is never modified. Rewriting creates a new dataset, resets
episode-relative timestamps, and preserves episode metadata.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset


INTERNAL_EPISODE_COLUMNS = {
    "episode_index",
    "tasks",
    "length",
    "data/chunk_index",
    "data/file_index",
    "dataset_from_index",
    "dataset_to_index",
    "meta/episodes/chunk_index",
    "meta/episodes/file_index",
}


def find_first_sustained_motion(
    actions: np.ndarray,
    *,
    threshold: float,
    min_moving_frames: int,
) -> int:
    """Return the first frame of sustained displacement from the initial action."""
    if actions.ndim != 2 or len(actions) == 0:
        raise ValueError(f"Expected non-empty [T,D] actions, got {actions.shape}.")
    if not np.isfinite(actions).all():
        raise ValueError("Motion feature contains non-finite values.")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("motion_threshold must be non-negative.")
    if min_moving_frames <= 0:
        raise ValueError("min_moving_frames must be positive.")

    moving = np.max(np.abs(actions - actions[0]), axis=1) > threshold
    if len(moving) < min_moving_frames:
        return len(actions)
    sustained = np.convolve(
        moving.astype(np.int32),
        np.ones(min_moving_frames, dtype=np.int32),
        mode="valid",
    )
    starts = np.flatnonzero(sustained == min_moving_frames)
    return int(starts[0]) if len(starts) else len(actions)


def build_trim_plan(
    dataset: LeRobotDataset,
    *,
    motion_threshold: float,
    min_moving_frames: int,
    keep_static_seconds: float,
    motion_feature: str = "action",
    dimensions: list[int] | None = None,
) -> pd.DataFrame:
    if not np.isfinite(keep_static_seconds) or keep_static_seconds < 0:
        raise ValueError("keep_static_seconds must be non-negative.")

    if motion_feature not in dataset.meta.features:
        raise ValueError(f"Unknown motion feature: {motion_feature}")
    table = dataset.hf_dataset.select_columns([motion_feature]).with_format("numpy")
    keep_frames = int(round(keep_static_seconds * dataset.fps))
    rows: list[dict[str, Any]] = []

    for episode_index in range(dataset.meta.total_episodes):
        episode = dataset.meta.episodes[episode_index]
        start, end = int(episode["dataset_from_index"]), int(episode["dataset_to_index"])
        episode_actions = np.asarray(table[start:end][motion_feature], dtype=np.float64)
        if episode_actions.ndim == 1:
            episode_actions = episode_actions[:, None]
        if dimensions is not None:
            if not dimensions or min(dimensions) < 0 or max(dimensions) >= episode_actions.shape[1]:
                raise ValueError(f"Invalid dimensions {dimensions} for {motion_feature}: {episode_actions.shape}")
            episode_actions = episode_actions[:, dimensions]
        first_motion = find_first_sustained_motion(
            episode_actions,
            threshold=motion_threshold,
            min_moving_frames=min_moving_frames,
        )
        motion_found = first_motion < len(episode_actions)
        trim_frames = max(first_motion - keep_frames, 0) if motion_found else 0
        rows.append(
            {
                "episode_index": episode_index,
                "original_frames": len(episode_actions),
                "motion_found": motion_found,
                "motion_detected": motion_found,
                "first_sustained_motion_frame": first_motion if motion_found else None,
                "initial_static_seconds": first_motion / dataset.fps,
                "trim_frames": trim_frames,
                "trim_seconds": trim_frames / dataset.fps,
                "output_frames": len(episode_actions) - trim_frames,
            }
        )
    return pd.DataFrame(rows)


def _task_lookup(dataset: LeRobotDataset) -> dict[int, str]:
    return {int(row.task_index): str(task) for task, row in dataset.meta.tasks.iterrows()}


def _extra_episode_metadata(episode: dict[str, Any], video_keys: list[str]) -> dict[str, Any]:
    video_prefixes = tuple(f"videos/{key}/" for key in video_keys)
    result = {}
    for key, value in episode.items():
        if key in INTERNAL_EPISODE_COLUMNS or key.startswith(("stats/", *video_prefixes)):
            continue
        if isinstance(value, np.generic):
            value = value.item()
        result[key] = value
    return result


def _restore_feature_shape(value: Any, feature: dict[str, Any]) -> Any:
    """Undo scalar squeezing performed by Hugging Face parquet decoding."""
    if feature["dtype"] == "string":
        return value
    expected_shape = tuple(feature["shape"])
    if feature["dtype"] == "image":
        return np.asarray(value)
    array = np.asarray(value, dtype=feature["dtype"])
    return array.reshape(expected_shape)


class EpisodeVideoReader:
    def __init__(self, dataset: LeRobotDataset, episode_index: int, trim_frames: int):
        import cv2

        self.captures: dict[str, cv2.VideoCapture] = {}
        episode = dataset.meta.episodes[episode_index]
        for key in dataset.meta.video_keys:
            path = dataset.root / dataset.meta.get_video_file_path(episode_index, key)
            capture = cv2.VideoCapture(str(path))
            start = int(round(float(episode[f"videos/{key}/from_timestamp"]) * dataset.fps))
            if not capture.isOpened() or not capture.set(cv2.CAP_PROP_POS_FRAMES, start + trim_frames):
                capture.release()
                self.close()
                raise RuntimeError(f"Could not open video: {path}")
            self.captures[key] = capture

    def read(self) -> dict[str, np.ndarray]:
        import cv2

        frames = {}
        for key, capture in self.captures.items():
            ok, bgr = capture.read()
            if not ok:
                raise RuntimeError(f"Video ended early while reading '{key}'.")
            frames[key] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return frames

    def close(self) -> None:
        for capture in self.captures.values():
            capture.release()


def rewrite_dataset(
    source: LeRobotDataset,
    *,
    destination: Path,
    output_repo_id: str,
    plan: pd.DataFrame,
    vcodec: str,
    image_writer_threads: int,
) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import DEFAULT_FEATURES

    if destination.resolve().is_relative_to(source.root.resolve()):
        raise ValueError("Output must be outside the source dataset.")
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    temporary = destination.with_name(f"{destination.name}.incomplete")
    if temporary.exists():
        raise FileExistsError(f"Incomplete destination already exists: {temporary}")

    features = {key: value for key, value in source.meta.features.items() if key not in DEFAULT_FEATURES}
    target = LeRobotDataset.create(
        repo_id=output_repo_id,
        root=temporary,
        fps=source.fps,
        robot_type=source.meta.robot_type,
        features=features,
        use_videos=bool(source.meta.video_keys),
        image_writer_threads=image_writer_threads,
        vcodec=vcodec,
    )
    tasks = _task_lookup(source)
    table = source.hf_dataset.with_format(None)

    try:
        for plan_row in plan.itertuples(index=False):
            episode_index = int(plan_row.episode_index)
            trim_frames = int(plan_row.trim_frames)
            episode = source.meta.episodes[episode_index]
            positions = range(int(episode["dataset_from_index"]) + trim_frames, int(episode["dataset_to_index"]))
            reader = EpisodeVideoReader(source, episode_index, trim_frames)
            try:
                for source_position in positions:
                    record = table[source_position]
                    frame = {
                        key: _restore_feature_shape(value, source.meta.features[key])
                        for key, value in record.items()
                        if key not in DEFAULT_FEATURES and key not in source.meta.video_keys
                    }
                    frame["task"] = tasks[int(record["task_index"])]
                    for key, rgb in reader.read().items():
                        frame[key] = rgb
                    target.add_frame(frame)
            finally:
                reader.close()

            target.save_episode(
                parallel_encoding=False,
                extra_episode_metadata=_extra_episode_metadata(episode, source.meta.video_keys),
            )
            logging.info(
                "Saved episode %d/%d: trimmed=%d output=%d",
                episode_index + 1,
                source.meta.total_episodes,
                trim_frames,
                len(positions),
            )
        target.finalize()
        temporary.rename(destination)
    except Exception:
        target.stop_image_writer()
        logging.exception("Rewrite failed; partial output retained at %s", temporary)
        raise
