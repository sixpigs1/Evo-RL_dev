"""One prefix per observation, with no access to later images or other episodes."""

from functools import lru_cache

import numpy as np
import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence

from lerobot.utils.recording_annotations import normalize_episode_success_label


def episode_costs(flags, penalty):
    """Remaining frame cost, excluding any takeover on the terminal observation."""
    flags = np.asarray(flags, dtype=np.int8)
    costs = np.ones(len(flags), dtype=np.float32)
    costs[-1] = 0
    costs[:-2] += penalty * (np.diff(flags[:-1]) == 1)
    return costs[::-1].cumsum()[::-1].copy()


def history_indices(end, count):
    return np.linspace(0, end, count, dtype=int)


class Prefixes:
    def __init__(self, dataset, cfg, success_field, training=False):
        self.dataset, self.cfg = dataset, cfg
        self.proc = None
        self.cached = None
        cameras = dataset.meta.camera_keys
        if cfg.camera is None and len(cameras) == 1:
            cfg.camera = cameras[0]
        if cfg.camera not in cameras:
            raise ValueError(f"Set --value.camera to one of {cameras}")
        self.fps = float(dataset.meta.fps)
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Expected positive dataset fps")
        frames = dataset.hf_dataset.with_format(None)
        self.raw = frames

        def col(key):
            return np.asarray(frames[key]).reshape(-1)

        self.episodes = col("episode_index")
        self.indices = col("index")
        self.frames = col("frame_index")
        self.timestamps = col("timestamp")
        self.tasks = col(cfg.task_index_feature)
        if np.any(self.indices < 0) or len(np.unique(self.indices)) != len(self.indices):
            raise ValueError("Expected distinct nonnegative frame indices")
        if cfg.camera in frames.column_names and cfg.camera not in dataset.meta.video_keys:
            self.raw = frames.select_columns([cfg.camera])
        reward = cfg.reward
        if reward is None or reward.mode not in ("time", "time_takeover"):
            raise ValueError("Expected time-based rewards in the RynnValue configuration")
        self.penalty = reward.takeover_cost if reward.mode == "time_takeover" else 0
        field = reward.intervention_field
        if reward.mode == "time_takeover" and field not in frames.column_names:
            raise ValueError(f"Missing {field}; use --reward.mode=time without interventions")
        self.flags = col(field) if field in frames.column_names else np.zeros(len(frames))
        if not np.isin(self.flags, [0, 1]).all():
            raise ValueError("Invalid intervention labels")
        self.rows = {}
        self.success = set()
        self.targets = {}
        meta = dataset.meta.episodes.with_format(None)
        order = np.argsort(self.episodes, kind="stable")
        groups = np.split(order, np.flatnonzero(np.diff(self.episodes[order])) + 1)
        grouped = {int(self.episodes[g[0]]): g for g in groups if len(g)}
        for entry in meta:
            i = int(entry["episode_index"])
            if i not in grouped:
                continue
            label = entry.get(success_field)
            if isinstance(label, (bool, int)) and label in (0, 1):
                label = "success" if label else "failure"
            label = normalize_episode_success_label(label)
            if label is None:
                raise ValueError(f"Missing {success_field} for episode {i}")
            if label == "success":
                self.success.add(i)
            ids = grouped[i]
            if i in self.rows or not np.array_equal(self.frames[ids], np.arange(entry["length"])):
                raise ValueError(f"Invalid frame order or incomplete episode {i}")
            self.rows[i] = ids
            if training and i in self.success:
                self.targets[i] = episode_costs(self.flags[ids], self.penalty) / self.fps
        if self.rows.keys() != set(self.episodes):
            raise ValueError("Missing episode metadata")

    def __len__(self):
        return len(self.indices)

    def _read(self, row):
        key = self.cfg.camera
        if key in self.dataset.meta.video_keys:
            x = self.dataset._query_videos({key: [float(self.timestamps[row])]}, int(self.episodes[row]))[key]
            image = Image.fromarray((x * 255).round().byte().permute(1, 2, 0).numpy())
        else:
            image = self.raw[int(row)][key]
        return image.convert("RGB").resize((self.cfg.image_width, self.cfg.image_height))

    def __getitem__(self, row):
        cfg = self.cfg
        if self.proc is None:
            from transformers import AutoProcessor

            self.proc = AutoProcessor.from_pretrained(
                cfg.model_id, revision=cfg.revision, trust_remote_code=cfg.trust_remote_code
            )
            self.cached = lru_cache(maxsize=cfg.cache_frames)(self._read)
        i = int(self.episodes[row])
        times = history_indices(self.frames[row], cfg.history_frames)
        task = cfg.instruction or str(self.dataset.meta.tasks.iloc[int(self.tasks[row])].name)
        rows = self.rows[i][times]
        images = {j: self.cached(int(j)) for j in np.unique(rows)}
        x = self.proc.process_episode(
            instruction=task,
            images=[images[j] for j in rows],
            robot_description=cfg.robot_description,
            camera_description=cfg.camera_description,
        )
        result = {k: x[k].flatten(0, 1) for k in ("pixel_values", "image_grid_thw")}
        for k in ("input_ids", "attention_mask"):
            result[k] = x[k].reshape(-1)
        result["index"] = int(self.indices[row])
        result["pad_id"] = getattr(getattr(self.proc, "tokenizer", None), "pad_token_id", None) or 0
        if i in self.targets:
            result["value"] = torch.from_numpy(self.targets[i][times])
            result["relative_value"] = torch.tensor(np.diff(times) / self.fps, dtype=torch.float32)
        return result


def collate(rows):
    batch = {"index": torch.tensor([r["index"] for r in rows])}
    for key in ("input_ids", "attention_mask"):
        batch[key] = pad_sequence(
            [r[key] for r in rows],
            batch_first=True,
            padding_value=rows[0]["pad_id"] if key == "input_ids" else 0,
        )
    for key in ("pixel_values", "image_grid_thw", "value", "relative_value"):
        if key in rows[0]:
            batch[key] = torch.cat([r[key] for r in rows])
    return batch


def model_inputs(batch):
    return {k: v for k, v in batch.items() if k != "index"}


def make_rynnvalue_pre_post_processors(config, dataset_stats=None, **kwargs):
    # Tokenization is performed by the prefix workers before collation.
    return model_inputs, torch.nn.Identity()
