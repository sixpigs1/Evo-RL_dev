from types import SimpleNamespace

import torch

from evo_rlt.adapters.lerobot.policies.action_coordinates import bind_chunk_postprocessor
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    PolicyProcessorPipeline,
    RelativeActionsProcessorStep,
)
from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action


def test_queued_chunk_uses_its_original_anchor_and_rtc_can_rebase():
    relative = RelativeActionsProcessorStep(enabled=True, exclude_joints=["gripper"], action_names=["arm", "gripper"])
    absolute = AbsoluteActionsProcessorStep(enabled=True, relative_step=relative)
    pre = PolicyProcessorPipeline(steps=[relative])
    post = PolicyProcessorPipeline(
        steps=[absolute],
        to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action,
    )
    policy = SimpleNamespace()
    preprocess, postprocess = bind_chunk_postprocessor(policy, pre, post)
    original = preprocess({"observation.state": torch.tensor([[10.0, 20.0]])})
    current = preprocess({"observation.state": torch.tensor([[15.0, 30.0]])})

    chunk = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    expected = torch.tensor([[[11.0, 2.0], [13.0, 4.0]]])
    torch.testing.assert_close(policy._rlt_postprocess_chunk(chunk, original), expected)
    rebased = policy._rlt_rebase_actions(
        chunk[0], original["rlt.action_anchor_state"], current["rlt.action_anchor_state"]
    )
    torch.testing.assert_close(policy._rlt_postprocess_chunk(rebased.unsqueeze(0), current), expected)
    torch.testing.assert_close(postprocess(expected), expected)
