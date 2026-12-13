#!/usr/bin/env python

import pytest
import torch
from torch.utils.data import DataLoader

from lerobot.configs.train import ACPConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.rl.acp_hook import build_acp_raw_batch_hook
from lerobot.rl.acp_tags import ACP_NEGATIVE_TAG, ACP_POSITIVE_TAG


def test_acp_hook_accepts_integer_indicators():
    hook = build_acp_raw_batch_hook(
        ACPConfig(
            enable=True,
            indicator_field="acp_indicator",
            indicator_dropout_prob=0.0,
        ),
        seed=42,
    )
    batch = {
        "task": ["pick bottle", "place bottle"],
        "acp_indicator": torch.tensor([1, 0], dtype=torch.int64),
    }

    out = hook(batch, 0)
    assert out["task"] == [
        f"pick bottle\n{ACP_POSITIVE_TAG}",
        "place bottle",
    ]


def test_acp_hook_can_keep_legacy_negative_tags():
    hook = build_acp_raw_batch_hook(
        ACPConfig(
            enable=True,
            indicator_field="complementary_info.acp_indicator",
            tag_negative_prompts=True,
            indicator_dropout_prob=0.0,
        ),
        seed=42,
    )
    batch = {
        "task": ["pick bottle", "place bottle"],
        "complementary_info.acp_indicator": torch.tensor([1, 0], dtype=torch.int64),
    }

    out = hook(batch, 0)
    assert out["task"] == [f"pick bottle\n{ACP_POSITIVE_TAG}", f"place bottle\n{ACP_NEGATIVE_TAG}"]


def test_acp_hook_dropout_keeps_original_task():
    hook = build_acp_raw_batch_hook(
        ACPConfig(
            enable=True,
            indicator_field="complementary_info.acp_indicator",
            indicator_dropout_prob=1.0,
        ),
        seed=42,
    )
    batch = {
        "task": ["pick bottle", "place bottle"],
        "complementary_info.acp_indicator": torch.tensor([1, 0], dtype=torch.int64),
    }

    out = hook(batch, 0)
    assert out["task"] == ["pick bottle", "place bottle"]


def test_acp_hook_missing_indicator_skips():
    hook = build_acp_raw_batch_hook(
        ACPConfig(enable=True, indicator_field="missing_field"),
        seed=42,
    )
    batch = {"task": ["pick bottle"]}
    with pytest.raises(KeyError, match="missing_field"):
        hook(batch, 0)


def test_acp_hook_non_integer_type_raises():
    hook = build_acp_raw_batch_hook(
        ACPConfig(
            enable=True,
            indicator_field="acp_indicator",
            indicator_dropout_prob=0.0,
        ),
        seed=42,
    )
    batch = {
        "task": ["pick bottle", "place bottle"],
        "acp_indicator": torch.tensor([1.0, 0.0], dtype=torch.float32),
    }
    with pytest.raises(TypeError, match="integer 0/1"):
        hook(batch, 0)


def test_acp_hook_non_binary_value_raises():
    hook = build_acp_raw_batch_hook(
        ACPConfig(
            enable=True,
            indicator_field="acp_indicator",
            indicator_dropout_prob=0.0,
        ),
        seed=42,
    )
    batch = {
        "task": ["pick bottle", "place bottle"],
        "acp_indicator": torch.tensor([2, 0], dtype=torch.int64),
    }
    with pytest.raises(ValueError, match="must be 0 or 1"):
        hook(batch, 0)


def _load_real_batch_or_skip(batch_size: int) -> dict:
    repo_id = "local/eval_so101_pick_place_bottle_v0"
    try:
        dataset = LeRobotDataset(repo_id, download_videos=False)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        return next(iter(dataloader))
    except Exception as e:
        pytest.skip(f"Cannot load local dataset '{repo_id}': {e}")


@pytest.mark.parametrize("batch_size", [1, 3])
def test_acp_hook_with_real_local_dataset_batch(batch_size: int):
    batch = _load_real_batch_or_skip(batch_size)
    assert "task" in batch
    assert "complementary_info.acp_indicator" not in batch

    indicators = torch.randint(0, 2, (batch_size,), dtype=torch.int64)
    batch["complementary_info.acp_indicator"] = indicators

    hook = build_acp_raw_batch_hook(
        ACPConfig(
            enable=True,
            indicator_field="complementary_info.acp_indicator",
            indicator_dropout_prob=0.0,
        ),
        seed=42,
    )
    original_tasks = list(batch["task"])
    out = hook(batch, 0)

    assert len(out["task"]) == batch_size
    for i in range(batch_size):
        expected = original_tasks[i] + ("\n" + ACP_POSITIVE_TAG if indicators[i].item() else "")
        assert out["task"][i] == expected


@pytest.mark.parametrize("use_custom_field", [False, True])
def test_evo1_reads_conditioned_instruction(use_custom_field):
    from types import SimpleNamespace

    from lerobot.policies.evo1.modeling_evo1 import EVO1Policy
    from lerobot.policies.evo1.processor_evo1 import evo1_batch_to_transition
    from lerobot.processor.converters import transition_to_batch

    cfg = ACPConfig(enable=True, indicator_dropout_prob=0.0)
    hook = build_acp_raw_batch_hook(cfg, seed=17, task_field="instruction")
    batch = {"task": ["pick", "place"], cfg.indicator_field: torch.tensor([[1], [0]])}
    if use_custom_field:
        batch["instruction"] = ["lift", "release"]
    converted = transition_to_batch(evo1_batch_to_transition(hook(batch, 0)))
    policy = SimpleNamespace(config=SimpleNamespace(task_field="instruction"))
    tasks = EVO1Policy._normalize_task_batch(policy, converted)
    assert tasks == ([f"lift\n{ACP_POSITIVE_TAG}", "release"] if use_custom_field
                     else [f"pick\n{ACP_POSITIVE_TAG}", "place"])
