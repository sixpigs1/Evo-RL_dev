from types import SimpleNamespace

import numpy as np
import pytest
import torch
from datasets import Dataset

from lerobot.policies.action_chunk_buffer import AsyncInferenceConfig
from lerobot.policies.local_chunk_inference import LocalChunkInference
from lerobot.policies.pi05.processor_pi05 import relative_training_stats
from lerobot.processor.relative_action_processor import to_absolute_actions, to_relative_actions


@pytest.mark.parametrize("prefetch", [True, False])
def test_custom_chunk_policy_uses_shared_filter_and_reset(prefetch):
    calls = []
    config = SimpleNamespace(n_action_steps=4, device="cpu", use_amp=False)
    raw = torch.tensor([[[0, 0], [4, 1], [0, 1], [0, 0]]], dtype=torch.float32)
    policy = SimpleNamespace(config=config, reset=lambda: calls.append("reset"),
                             predict_action_chunk=lambda batch: raw)
    class Identity:
        def reset(self):
            pass

        def __call__(self, value):
            return value

    options = AsyncInferenceConfig(0, 0, smoothing_action_names=["elbow"], prefetch=prefetch)
    engine = LocalChunkInference(policy, Identity(), Identity(), options, task="pick", robot_type="mock",
                                action_dim=2, action_names=["elbow", "gripper"])
    obs = {"observation.state": np.zeros(2, dtype=np.float32)}
    try:
        first = engine.step(obs.copy(), 0)
        if prefetch:
            assert first is None
            engine.pending.result(2)
            first = engine.step(obs.copy(), 0)
        np.testing.assert_array_equal(first, [1, 0])
        np.testing.assert_array_equal(engine.step(obs.copy(), 1), [2, 1])
        assert calls == ["reset"]
        engine.invalidate()
        assert engine.remaining(0) == 0
    finally:
        engine.close()


def test_relative_statistics_and_gripper_use_episode_local_targets():
    names = ["elbow", "gripper"]
    table = Dataset.from_dict({"episode_index": [0, 0, 1], "action": [[2, 8], [4, 6], [101, 7]],
                               "observation.state": [[1, 8], [2, 6], [100, 7]]})
    feature = {"names": names}
    dataset = SimpleNamespace(hf_dataset=table, meta=SimpleNamespace(
        features={"action": feature, "observation.state": feature}, stats={}))
    config = SimpleNamespace(action_feature_names=None, relative_exclude_joints=["gripper"],
                             action_delta_indices=[0, 1], mask_action_padding_loss=True)
    stats = relative_training_stats(dataset, config)["action"]
    np.testing.assert_allclose(stats["mean"], [1.75, 6.75])
    assert config.action_feature_names == names
    state = torch.tensor([[20., 7.]])
    targets = torch.tensor([[[21., 2.], [25., 6.]]])
    relative = to_relative_actions(targets, state, [True, False])
    torch.testing.assert_close(relative, torch.tensor([[[1., 2.], [5., 6.]]]))
    torch.testing.assert_close(to_absolute_actions(relative, state, [True, False]), targets)

def test_relative_checkpoint_reload_pairs_state_and_keeps_gripper_absolute(tmp_path):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.processor import PolicyProcessorPipeline
    from lerobot.processor.relative_action_processor import AbsoluteActionsProcessorStep, RelativeActionsProcessorStep

    names = ["left_elbow", "left_gripper", "right_elbow", "right_gripper"]
    relative = RelativeActionsProcessorStep(True, ["gripper"], names)
    for name, step in [("policy_preprocessor", relative),
                       ("policy_postprocessor", AbsoluteActionsProcessorStep(True, relative))]:
        PolicyProcessorPipeline(name=name, steps=[step]).save_pretrained(tmp_path)
    pre, post = make_pre_post_processors(PI05Config(use_relative_actions=True), pretrained_path=tmp_path)
    pre({"observation.state": torch.tensor([[1., 2., 3., 4.]])})
    torch.testing.assert_close(post(torch.ones(1, 4)), torch.tensor([[2., 1., 4., 1.]]))
    pre.reset()
    with pytest.raises(RuntimeError, match="cached"):
        post(torch.ones(1, 4))
