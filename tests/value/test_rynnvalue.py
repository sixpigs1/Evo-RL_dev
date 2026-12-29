"""Offline contract tests. No remote code or model download required."""

from types import SimpleNamespace

import draccus
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch
from accelerate import Accelerator
from datasets import Dataset
from torch import nn

from lerobot.configs.value import (
    ValueInferenceACPConfig,
    ValueInferenceDatasetConfig,
    ValueInferencePipelineConfig,
)
from lerobot.configs.value_train import ValueTrainPipelineConfig
from lerobot.scripts import lerobot_value_infer as infer
from lerobot.values.rynnvalue import modeling_rynnvalue as modeling
from lerobot.values.rynnvalue.configuration_rynnvalue import RynnValueConfig
from lerobot.values.rynnvalue.labeling import label
from lerobot.values.rynnvalue.processor_rynnvalue import Prefixes, episode_costs, history_indices
from lerobot.values.rynnvalue.training import schedule, split, train


def test_costs():
    np.testing.assert_array_equal(episode_costs([1, 0, 1, 1, 0, 1], 10), [15, 14, 3, 2, 1, 0])
    np.testing.assert_array_equal(episode_costs([1], 10), [0])
    assert history_indices(0, 8).tolist() == [0] * 8
    assert history_indices(15, 4).tolist() == [0, 5, 10, 15]


def test_sampling():
    cfg = RynnValueConfig(device="cpu", val_episodes=[8], prefixes_per_episode=3)
    ids, val = split([2, 8, 9], cfg, 123)
    assert ids == [2, 9] and val == [8]
    rows = {2: np.arange(4), 9: np.arange(4, 7)}

    def stream(start, world, rank):
        return list(schedule(rows, ids, cfg, 123, start, 36, world, rank))

    all_rows = stream(0, 1, 0)
    for i in range(4):
        assert stream(0, 4, i) == all_rows[i::4]
        assert stream(16, 4, i) == all_rows[16 + i :: 4]


def test_quota_and_bootstrap():
    ds = SimpleNamespace(
        rows={1: np.arange(4), 4: np.arange(4, 8)},
        success={1},
        tasks=np.repeat([0, 1], 4),
        flags=np.zeros(8),
        penalty=0,
        fps=2,
    )
    cfg = ValueInferenceACPConfig(
        threshold_scope="global", include_forced_in_ratio=True, positive_ratio=0.5, smoothing_window=3
    )
    values, adv, positive, valid = label(ds, [10] * 4 + [2] * 4, np.array([0, 0, 0, 1, 1, 0, 0, 0]), cfg)
    assert values.tolist() == [10] * 4 + [2] * 4
    assert adv.tolist() == [8.5, 9, 9.5, 0, -1.5, -1, -0.5, 0]
    assert positive[valid].sum() == 3
    assert positive.tolist() == [0, 1, 1, 1, 1, 0, 0, 0]
    cfg.smoothing_window = 2
    with pytest.raises(ValueError):
        cfg.validate()


def test_adapter_starts_as_identity_and_updates():
    base = nn.Linear(4, 3).requires_grad_(False)
    adapter = modeling.LoRA(base, RynnValueConfig(device="cpu", lora_dropout=0))
    x = torch.ones(2, 4)
    initial = base(x).detach()
    torch.testing.assert_close(adapter(x), initial)
    optimizer = torch.optim.SGD(adapter.parameters(), lr=0.1)
    adapter(x).sum().backward()
    optimizer.step()
    assert not torch.equal(adapter(x), initial)
    torch.testing.assert_close(base(x), initial)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.value_heads = nn.ModuleList([nn.Linear(1, 1)])
        self.relative_value_head = nn.Linear(1, 1)
        self.frozen = nn.Linear(1, 1)

    def forward(self, input_ids, value=None, relative_value=None, **kwargs):
        x = torch.ones(len(input_ids) * 3, 1)
        y = self.value_heads[0](x).flatten()
        z = self.relative_value_head(x[: len(input_ids) * 2]).flatten()
        return SimpleNamespace(
            value=SimpleNamespace(pred_value=y, loss=None if value is None else (y - value) ** 2),
            relative=SimpleNamespace(loss=None if value is None else (z - relative_value) ** 2),
        )


class Processor:
    def process_episode(self, instruction, images, **kwargs):
        assert len(images) == 3
        x = torch.ones(1, len(instruction), dtype=torch.long)
        return {
            "input_ids": x,
            "attention_mask": x,
            "pixel_values": torch.zeros(1, 3, 4),
            "image_grid_thw": torch.ones(1, 3, 3),
        }


def test_train_reload_and_label(tmp_path, monkeypatch):
    from transformers import AutoProcessor

    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *a, **k: Processor())
    monkeypatch.setattr(modeling, "load_backbone", lambda cfg: Tiny())
    monkeypatch.setattr(Prefixes, "_read", lambda self, row: row)
    frames = Dataset.from_dict(
        {
            "index": list(range(12)),
            "frame_index": list(range(4)) * 3,
            "episode_index": np.repeat([0, 1, 2], 4),
            "task_index": np.repeat([0, 1, 0], 4),
            "timestamp": [0, 0.1, 0.2, 0.3] * 3,
        }
    )
    meta = SimpleNamespace(
        camera_keys=["observation.images.cam"],
        fps=10,
        tasks=pd.DataFrame(index=["pick", "move object"]),
        features={
            "observation.images.cam": {
                "dtype": "video",
                "shape": (12, 12, 3),
                "names": ["height", "width", "channels"],
            }
        },
        episodes=Dataset.from_dict(
            {
                "episode_index": [0, 1, 2],
                "length": [4] * 3,
                "episode_success": ["success", "failure", "success"],
            }
        ),
    )
    ds = SimpleNamespace(meta=meta, hf_dataset=frames, root=tmp_path / "raw")
    ds.root.mkdir()
    cfg = draccus.parse(
        ValueTrainPipelineConfig,
        args=[
            "--dataset.repo_id=test",
            "--value.type=rynnvalue",
            "--value.mode=head",
            "--value.device=cpu",
            "--value.history_frames=3",
            "--reward.mode=time",
            "--batch_size=2",
            "--num_workers=0",
            "--steps=2",
            "--save_freq=1",
            f"--output_dir={tmp_path}/run",
        ],
    )
    cfg.validate()
    train(cfg, ds, Accelerator(cpu=True), None)
    first = cfg.output_dir / "checkpoints" / "000001"
    assert (first / "training_state" / "rank-0").is_dir()
    conf = first / "pretrained_model" / "value_train_config.json"
    resumed = ValueTrainPipelineConfig.from_pretrained(conf, cli_args=["--resume=true"])
    monkeypatch.setattr("sys.argv", ["lerobot-value-train", f"--config_path={conf}"])
    resumed.validate()
    resumed.output_dir = tmp_path / "resumed"
    train(resumed, ds, Accelerator(cpu=True), None)
    from safetensors.torch import load_file

    def weights(root):
        return load_file(root / "checkpoints/last/pretrained_model/model.safetensors")

    for k, v in weights(cfg.output_dir).items():
        assert "frozen" not in k
        torch.testing.assert_close(v, weights(resumed.output_dir)[k])
    pipeline = ValueInferencePipelineConfig(
        dataset=ValueInferenceDatasetConfig(repo_id="test"),
        dataset_copy_dir=tmp_path / "copy",
        output_dir=tmp_path / "infer",
    )
    pipeline.inference.checkpoint_path = str(cfg.output_dir)
    pipeline.runtime.device = "cpu"
    pipeline.runtime.num_workers = 0
    pipeline.runtime.batch_size = 5
    pipeline.acp.enable = True
    monkeypatch.setattr(infer, "_load_dataset_distributed", lambda *a: ds)
    path = "data/chunk-000/file-000.parquet"
    (ds.root / path).parent.mkdir(parents=True)
    (ds.root / "meta").mkdir()
    (ds.root / "meta/info.json").write_text('{"features":{}}')
    frames.to_parquet(str(ds.root / path))

    result = infer.run_value_inference_pipeline(pipeline, Accelerator(cpu=True))
    assert result["num_frames"] == 12
    assert pipeline.acp.value_field not in pq.read_table(ds.root / path).column_names
    written = pq.read_table(pipeline.dataset_copy_dir / path)
    assert np.isfinite(written[pipeline.acp.value_field].to_numpy()).all()
    assert set(written[pipeline.acp.indicator_field].to_pylist()) == {0, 1}
