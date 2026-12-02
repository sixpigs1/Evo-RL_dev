"""Remote action backend for the shared asynchronous recording controller."""

import pickle
import time

import grpc
import numpy as np

from lerobot.async_inference.helpers import (
    RemotePolicyConfig,
    TimedObservation,
    map_robot_keys_to_lerobot_features,
)
from lerobot.policies.action_chunk_buffer import AsyncActionBuffer
from lerobot.transport import services_pb2, services_pb2_grpc
from lerobot.transport.utils import grpc_channel_options, send_bytes_in_chunks


class RemotePolicyActionClient(AsyncActionBuffer):
    uses_raw_observation = True

    def __init__(self, cfg, robot, action_dim):
        super().__init__(cfg.async_inference, horizon=cfg.actions_per_chunk, action_dim=action_dim)
        self.task = cfg.dataset.single_task
        self.horizon = cfg.actions_per_chunk
        self.sequence = 0
        self.channel = grpc.insecure_channel(cfg.server_address, grpc_channel_options(enable_retries=False))
        self.stub = services_pb2_grpc.AsyncInferenceStub(self.channel)
        specs = RemotePolicyConfig(
            cfg.policy_type, cfg.pretrained_name_or_path, map_robot_keys_to_lerobot_features(robot),
            self.horizon, cfg.policy_device, cfg.dataset.rename_map,
        )
        try:
            self.stub.Ready(services_pb2.Empty(), timeout=10)
            self.stub.SendPolicyInstructions(
                services_pb2.PolicySetup(data=pickle.dumps(specs)), timeout=120
            )
        except Exception:
            self.close()
            raise

    def close(self, *, wait=True):
        self.channel.close()
        super().close(wait=wait)

    def _predict(self, observation, reset):
        # Every request uses a fresh observation and invokes predict_action_chunk.
        # Sequence IDs stay unique across episodes and handovers.
        start = self.sequence
        self.sequence += self.horizon
        observation["task"] = self.task
        timed = TimedObservation(time.time(), start, observation, must_go=True)
        chunks = send_bytes_in_chunks(
            pickle.dumps(timed), services_pb2.Observation, log_prefix="[HIL]", silent=True
        )
        deadline = time.monotonic() + self.config.inference_timeout_s
        self.stub.SendObservations(chunks, timeout=self.config.inference_timeout_s)
        response = self.stub.GetActions(services_pb2.Empty(), timeout=max(0.001, deadline - time.monotonic()))
        if not response.data:
            raise ConnectionError("Policy server returned no action chunk.")
        actions = pickle.loads(response.data)  # nosec - trusted policy server
        if len(actions) != self.horizon or any(
            action.get_timestep() != start + index for index, action in enumerate(actions)
        ):
            raise ValueError("Policy server returned missing or misaligned action steps.")
        chunk = np.asarray([action.get_action().detach().float().cpu().numpy() for action in actions], dtype=np.float32)
        return chunk, time.perf_counter()
