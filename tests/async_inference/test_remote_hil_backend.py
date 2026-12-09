import pickle
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

grpc = pytest.importorskip("grpc")

from lerobot.async_inference.helpers import TimedAction
from lerobot.policies.action_chunk_buffer import AsyncInferenceConfig
from lerobot.scripts import lerobot_human_inloop_remote_infer as remote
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
