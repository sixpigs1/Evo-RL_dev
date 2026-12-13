"""Local policy action prediction for the asynchronous controller."""

from contextlib import nullcontext
from time import perf_counter

import torch

from lerobot.policies.action_chunk_buffer import AsyncActionBuffer
from lerobot.policies.utils import prepare_observation_for_inference


class LocalChunkInference(AsyncActionBuffer):
    def __init__(self, policy, preprocessor, postprocessor, config, *, task, robot_type, action_dim, action_names=()):
        if config.rtc.enabled:
            raise ValueError("This RTC option requires the remote chunk backend.")
        if config.smoothing_action_names and getattr(policy.config, "action_smoothing_indices", []):
            raise ValueError("Select either model or controller smoothing.")
        super().__init__(
            config, horizon=policy.config.n_action_steps, action_dim=action_dim, action_names=action_names
        )
        self.policy = policy
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.task = task
        self.robot_type = robot_type

    def _predict(self, observation, reset):
        if reset:
            self.policy.reset()
            self.preprocessor.reset()
            self.postprocessor.reset()
        device = torch.device(self.policy.config.device)
        amp_dtype = getattr(self.policy.config, "inference_autocast_dtype", "float16")
        with (
            torch.inference_mode(),
            torch.autocast(device_type="cuda", dtype=getattr(torch, amp_dtype))
            if device.type == "cuda" and self.policy.config.use_amp
            else nullcontext(),
        ):
            batch = prepare_observation_for_inference(observation, device, self.task, self.robot_type)
            raw = self.policy.predict_action_chunk(self.preprocessor(batch))
            raw = raw[0, : self.policy.config.n_action_steps]
            actions = self.postprocessor(raw).to(device="cpu", dtype=torch.float32).numpy()
        if actions.shape != (len(raw), self.action_dim):
            raise ValueError(f"Invalid policy action chunk with shape {actions.shape}.")
        return actions, perf_counter()
