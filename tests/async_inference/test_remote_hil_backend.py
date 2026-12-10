import pickle
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

grpc = pytest.importorskip("grpc")

from lerobot.async_inference.helpers import TimedAction
from lerobot.policies.action_chunk_buffer import AsyncInferenceConfig
from lerobot.async_inference import remote_chunk_backend as remote
from lerobot.transport import services_pb2


def test_remote_backend_handles_bf16_and_propagates_disconnect(monkeypatch):
    stub = MagicMock()
    channel = MagicMock()
    monkeypatch.setattr(remote.grpc, "insecure_channel", lambda *_: channel)
    monkeypatch.setattr(remote.services_pb2_grpc, "AsyncInferenceStub", lambda _: stub)
    config = SimpleNamespace(
        async_inference=AsyncInferenceConfig(refill_steps=2, blend_steps=1),
        dataset=SimpleNamespace(single_task="pick", rename_map={}),
        actions_per_chunk=4,
        server_address="127.0.0.1:8080",
        policy_type="evo1",
        policy_device="cuda",
        pretrained_name_or_path="checkpoint",
    )
    robot = SimpleNamespace(observation_features={"joint.pos": float})
    backend = remote.RemotePolicyActionClient(config, robot, 1)
    try:
        actions = [
            TimedAction(0, tick, torch.tensor([tick], dtype=torch.bfloat16))
            for tick in range(4)
        ]
        stub.GetActions.return_value = services_pb2.Actions(data=pickle.dumps(actions))
        chunk, _ = backend._predict({"joint.pos": 1.0}, False)
        assert chunk.dtype == np.float32
        np.testing.assert_array_equal(chunk[:, 0], [0, 1, 2, 3])

        stub.GetActions.side_effect = grpc.RpcError("disconnected")
        with pytest.raises(grpc.RpcError, match="disconnected"):
            backend._predict({"joint.pos": 2.0}, False)
    finally:
        backend.close()
    channel.close.assert_called_once()


@pytest.mark.parametrize("rtc_enabled", [False, True])
def test_pi05_hil_loopback_with_real_policy_wrapper(monkeypatch, rtc_enabled):
    from concurrent.futures import ThreadPoolExecutor

    from lerobot.async_inference import policy_server as serving
    from lerobot.async_inference.configs import PolicyServerConfig
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.transport import services_pb2_grpc
    from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    policy = PI05Policy.__new__(PI05Policy)
    policy.config = SimpleNamespace(image_features={}, output_features={ACTION: SimpleNamespace(shape=(2,))},
                                    n_action_steps=4, use_amp=False, device="cpu")
    policy.eval = lambda: None
    policy.reset = lambda: None
    policy.to = lambda *_: policy
    policy._preprocess_images = lambda batch: ([], [])
    inputs = []
    raw = torch.arange(1, 5, dtype=torch.float32).view(1, 4, 1).expand(-1, -1, 2)

    def predict(*args, **kwargs):
        inputs.append(kwargs)
        return raw

    policy.model = SimpleNamespace(sample_actions=predict)
    monkeypatch.setattr(PI05Policy, "from_pretrained", lambda *_: policy)
    monkeypatch.setattr(serving, "get_policy_class", lambda _: PI05Policy)

    class Tokens:
        steps = ()

        def reset(self):
            pass

        def __call__(self, batch):
            return {OBS_LANGUAGE_TOKENS: torch.ones(1, 2, dtype=torch.long),
                    OBS_LANGUAGE_ATTENTION_MASK: torch.ones(1, 2, dtype=torch.bool)}

    class Identity(Tokens):
        def __call__(self, value):
            return value * 10

    monkeypatch.setattr(serving, "make_pre_post_processors", lambda *a, **k: (Tokens(), Identity()))
    names = {"left.pos": float, "right.pos": float}
    robot = SimpleNamespace(observation_features=names, action_features=names, robot_type="mock")
    service = serving.PolicyServer(PolicyServerConfig())
    with ThreadPoolExecutor(max_workers=2) as pool:
        server = grpc.server(pool)
        services_pb2_grpc.add_AsyncInferenceServicer_to_server(service, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        try:
            cfg = SimpleNamespace(async_inference=AsyncInferenceConfig(2, 1), dataset=SimpleNamespace(
                single_task="pick", rename_map={}), actions_per_chunk=4, server_address=f"127.0.0.1:{port}",
                policy_type="pi05", policy_device="cpu", pretrained_name_or_path="test")
            cfg.async_inference.rtc.enabled = rtc_enabled
            client = remote.RemotePolicyActionClient(cfg, robot, 2)
            try:
                observation = dict.fromkeys(names, 0.)
                assert client.step(observation, 0) is None
                client.pending.result(timeout=4)
                np.testing.assert_array_equal(client.step(observation, 1), [20., 20.])
                client.step(observation, 2)
                client.pending.result(timeout=4)
                prefix = inputs[-1].get("prev_chunk_left_over")
                if rtc_enabled:
                    torch.testing.assert_close(prefix, raw[:, 2:])
                    assert inputs[-1]["inference_delay"] == 1
                    assert inputs[-1]["execution_horizon"] == 2
                else:
                    assert prefix is None
                client.invalidate()
                client.step(observation, 3)
                client.pending.result(timeout=4)
                assert inputs[-1].get("prev_chunk_left_over") is None
                if rtc_enabled:
                    assert len(service.rtc_chunks) == 1
            finally:
                client.close()
        finally:
            server.stop(0).wait()


def test_rtc_request_rejects_server_without_capability_ack(monkeypatch):
    stub = MagicMock()
    channel = MagicMock()
    stub.SendPolicyInstructions.with_call.return_value = (
        services_pb2.Empty(), SimpleNamespace(trailing_metadata=lambda: ()),
    )
    monkeypatch.setattr(remote.grpc, "insecure_channel", lambda *_: channel)
    monkeypatch.setattr(remote.services_pb2_grpc, "AsyncInferenceStub", lambda _: stub)
    options = AsyncInferenceConfig(refill_steps=2, blend_steps=0)
    options.rtc.enabled = True
    cfg = SimpleNamespace(
        async_inference=options,
        dataset=SimpleNamespace(single_task="pick", rename_map={}),
        actions_per_chunk=4,
        server_address="127.0.0.1:8080",
        policy_type="pi05",
        policy_device="cpu",
        pretrained_name_or_path="checkpoint",
    )
    robot = SimpleNamespace(observation_features={"joint.pos": float})
    with pytest.raises(RuntimeError, match="did not acknowledge remote RTC"):
        remote.RemotePolicyActionClient(cfg, robot, 1)
    channel.close.assert_called_once()
