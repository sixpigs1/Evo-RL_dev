"""Remote action backend for the shared asynchronous recording controller."""

import pickle
import time
from collections import deque

import grpc
import numpy as np

from lerobot.async_inference.helpers import (
    BufferedActions,
    REMOTE_RTC_METADATA,
    RTCChunkReference,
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
        self.rtc = cfg.async_inference.rtc
        self.rtc_chunk_id = None
        self.rtc_chunk_tick = 0
        self.rtc_delays = deque(maxlen=5)
        if self.rtc.enabled and (
            self.mode != "action_chunk" or not self.prefetch or getattr(getattr(cfg, "acp_inference", None), "enable", False)
        ):
            super().close()
            raise ValueError("Remote RTC requires action_chunk mode, prefetch and ACP disabled.")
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
            rtc=self.rtc if self.rtc.enabled else None,
        )
        try:
            self.stub.Ready(services_pb2.Empty(), timeout=10)
            setup = services_pb2.PolicySetup(data=pickle.dumps(specs))
            if self.rtc.enabled:
                _, call = self.stub.SendPolicyInstructions.with_call(setup, timeout=120)
                if REMOTE_RTC_METADATA not in call.trailing_metadata():
                    raise RuntimeError("The policy server did not acknowledge remote RTC. Upgrade the server.")
            else:
                self.stub.SendPolicyInstructions(setup, timeout=120)
        except Exception:
            self.close()
            raise

    def close(self, *, wait=True):
        self.channel.close()
        super().close(wait=wait)

    def invalidate(self):
        super().invalidate()
        self.rtc_chunk_id = None
        self.rtc_delays.clear()

    def _submit_prediction(self, observation):
        if not self.rtc.enabled:
            return super()._submit_prediction(observation)
        reference = None
        if self.rtc_chunk_id is not None and self.remaining(self.request_tick):
            reference = RTCChunkReference(
                self.rtc_chunk_id, self.request_tick - self.rtc_chunk_tick, max(self.rtc_delays, default=0)
            )
        self.events.append({
            "request_tick": self.request_tick,
            "rtc_previous_chunk_id": reference.previous_chunk_id if reference else None,
            "rtc_prefix_offset": reference.offset if reference else None,
            "rtc_inference_delay_steps": reference.inference_delay if reference else None,
        })
        return self.worker.submit(self._predict, observation, self.reset_next, reference)

    def _accept(self, tick):
        accepted = super()._accept(tick)
        if self.rtc.enabled:
            self.rtc_delays.append(tick - self.request_tick)
            if accepted:
                self.rtc_chunk_id = self.sequence - self.horizon
                self.rtc_chunk_tick = self.request_tick
        return accepted

    def _predict(self, observation, reset, rtc_reference=None):
        # Every request uses a fresh observation and invokes predict_action_chunk.
        # Sequence IDs stay unique across episodes and handovers.
        start = self.sequence
        self.sequence += self.horizon
        observation["task"] = self.task
        timed = TimedObservation(
            time.time(), start, observation, must_go=True, reset_policy=reset, rtc_reference=rtc_reference
        )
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
