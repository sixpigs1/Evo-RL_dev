from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from lerobot.policies.pi05 import processor_pi05  # noqa: F401 - register serialized processor steps
from lerobot.processor import PolicyAction, PolicyProcessorPipeline
from lerobot.processor.relative_action_processor import reconnect_action_processors
from lerobot.processor.converters import (
    policy_action_to_transition,
    transition_to_policy_action,
)
from lerobot.utils.constants import (
    POLICY_POSTPROCESSOR_DEFAULT_NAME,
    POLICY_PREPROCESSOR_DEFAULT_NAME,
)


def load_pi05_tokenizer(tokenizer_path: str, **kwargs):
    path = Path(tokenizer_path).expanduser()
    if (path / "tokenizer.model").is_file() and not (path / "tokenizer.json").is_file():
        return AutoTokenizer.from_pretrained(str(path), use_fast=False, **kwargs)
    return AutoTokenizer.from_pretrained(tokenizer_path, **kwargs)


def _read_tokenizer_path(vla_pretrained_path: str) -> str:
    processor_path = Path(vla_pretrained_path) / f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json"
    processor_config = json.loads(processor_path.read_text())
    for step in processor_config["steps"]:
        if step.get("registry_name") == "tokenizer_processor":
            return step["config"]["tokenizer_name"]
    raise ValueError(f"tokenizer_processor not found in {processor_path}")


def load_sft_pi05_processors(
    vla_pretrained_path: str,
    tokenizer_path: str | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Load the SFT pi05 pre/post-processor pair verbatim from disk.

    The SFT JSON is the first source of truth for tokenizer identity. Callers may
    still pass an explicit local tokenizer snapshot to avoid network access.
    """
    if not vla_pretrained_path:
        raise ValueError(
            "vla_pretrained_path must be set; the SFT pi05 ckpt is the single source of "
            "QUANTILES stats — deploy parity depends on it."
        )

    tokenizer_path = tokenizer_path or _read_tokenizer_path(vla_pretrained_path)
    tokenizer = load_pi05_tokenizer(tokenizer_path)
    overrides = {
        "tokenizer_processor": {
            "tokenizer_name": tokenizer_path,
            "tokenizer": tokenizer,
        }
    }
    pre = PolicyProcessorPipeline.from_pretrained(
        pretrained_model_name_or_path=vla_pretrained_path,
        config_filename=f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json",
        overrides=overrides,
    )
    post = PolicyProcessorPipeline.from_pretrained(
        pretrained_model_name_or_path=vla_pretrained_path,
        config_filename=f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json",
        to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action,
    )
    reconnect_action_processors(pre, post)
    return pre, post
