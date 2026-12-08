import torch

from lerobot.policies.evo1.flow_matching import FlowmatchingActionHead


def test_guided_flow_uses_one_trajectory_and_preserves_mask():
    torch.manual_seed(123)
    head = FlowmatchingActionHead(
        embed_dim=8, hidden_dim=8, action_dim=6, horizon=2, per_action_dim=3,
        num_heads=2, num_layers=1, num_inference_timesteps=2,
    ).eval()
    base = torch.randn(1, 3, 8)
    positive = torch.randn(1, 4, 8)
    mask = torch.tensor([[1, 0, 1]])
    velocities = []
    handle = head.mlp_head.register_forward_hook(lambda _, args, out: velocities.append(out.clone()))
    try:
        torch.manual_seed(7)
        result = head.get_action(base, action_mask=mask, positive_tokens=positive, cfg_beta=1.5)
    finally:
        handle.remove()
    assert len(velocities) == 4
    torch.manual_seed(7)
    flat_mask = mask.repeat(1, 2)
    expected = (torch.rand(1, 6) * 2 - 1) * flat_mask
    for base_v, positive_v in zip(velocities[::2], velocities[1::2], strict=True):
        expected = (expected + 0.5 * (base_v + 1.5 * (positive_v - base_v))) * flat_mask
    torch.testing.assert_close(result, expected)
    for beta, context in [(0.0, base), (1.0, positive)]:
        torch.manual_seed(7)
        reference = head.get_action(context, action_mask=mask)
        torch.manual_seed(7)
        guided = head.get_action(base, action_mask=mask, positive_tokens=positive, cfg_beta=beta)
        torch.testing.assert_close(guided, reference)
