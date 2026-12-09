"""Remote action backend for the shared asynchronous recording controller."""

import pickle
import time

import grpc
import numpy as np

from lerobot.async_inference.helpers import (
    BufferedActions,
    RemotePolicyConfig,
    TimedAction,
    TimedObservation,
    map_robot_keys_to_lerobot_features,
)
from lerobot.policies.action_chunk_buffer import AsyncActionBuffer
from lerobot.transport import services_pb2, services_pb2_grpc
from lerobot.transport.utils import grpc_channel_options, send_bytes_in_chunks


class RemotePolicyActionClient(AsyncActionBuffer):
    uses_raw_observation = True

    def __init__(self, cfg, robot, action_dim):
        self.names = list(getattr(robot, "action_features", ()))
        self.mode = getattr(cfg, "inference_mode", "action_chunk")
        super().__init__(cfg.async_inference, horizon=cfg.actions_per_chunk, action_dim=action_dim, action_names=self.names)
        if self.mode in {"select_action", "select_action_buffered"}:
            self.prefetch = False
        dataset = getattr(cfg, "dataset", None)
        self.task = dataset.single_task if dataset is not None else cfg.task
        self.horizon = cfg.actions_per_chunk
        self.sequence = 0
        self.channel = grpc.insecure_channel(cfg.server_address, grpc_channel_options(enable_retries=False))
        self.stub = services_pb2_grpc.AsyncInferenceStub(self.channel)
        acp = getattr(cfg, "acp_inference", None)
        specs = RemotePolicyConfig(
            cfg.policy_type, cfg.pretrained_name_or_path, map_robot_keys_to_lerobot_features(robot),
            self.horizon, cfg.policy_device, dataset.rename_map if dataset is not None else cfg.rename_map,
            action_names=self.names, robot_type=getattr(robot, "robot_type", None),
            inference_mode=("select_action_buffered_async" if self.mode == "action_chunk" and getattr(acp, "enable", False) else self.mode),
            acp_enable=getattr(acp, "enable", False), acp_use_cfg=getattr(acp, "use_cfg", False),
            acp_cfg_beta=getattr(acp, "cfg_beta", 1.0), acp_velocity_cfg=getattr(acp, "velocity_cfg", False),
            controller_smoothing=bool(self.smoothing_indices),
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
        timed = TimedObservation(time.time(), start, observation, must_go=True, reset_policy=reset)
        chunks = send_bytes_in_chunks(
            pickle.dumps(timed), services_pb2.Observation, log_prefix="[HIL]", silent=True
        )
        deadline = time.monotonic() + self.config.inference_timeout_s
        self.stub.SendObservations(chunks, timeout=self.config.inference_timeout_s)
        response = self.stub.GetActions(services_pb2.Empty(), timeout=max(0.001, deadline - time.monotonic()))
        if not response.data:
            raise ConnectionError("Policy server returned no action chunk.")
        actions = pickle.loads(response.data)  # nosec - trusted policy server
        if isinstance(actions, dict):
            actions = [TimedAction(time.time(), start, actions)]
        elif isinstance(actions, BufferedActions):
            if actions.observation_timestep != start:
                raise ValueError("Received actions for a stale observation.")
            actions = actions.actions
        if not 0 < len(actions) <= self.horizon or any(
            action.get_timestep() != start + index for index, action in enumerate(actions)
        ):
            raise ValueError("Policy server returned missing or misaligned action steps.")
        values = [action.get_action() for action in actions]
        chunk = np.asarray([
            [value[name] for name in self.names] if isinstance(value, dict) else value.detach().float().cpu().numpy()
            for value in values
        ], dtype=np.float32)
        if chunk.shape != (len(actions), self.action_dim) or not np.isfinite(chunk).all():
            raise ValueError("Invalid remote action values.")
        return chunk, time.perf_counter()
