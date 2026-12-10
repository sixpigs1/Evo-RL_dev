"""Run one policy chunk prediction in the background and blend aligned targets."""

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import torch

from lerobot.policies.rtc.configuration_rtc import RTCConfig

logger = logging.getLogger(__name__)


def smooth_action_chunk(actions, indices):
    """Three-point temporal filter over selected channels of a (..., time, action) tensor."""
    if not indices or actions.shape[-2] <= 1:
        return actions
    if min(indices) < 0 or max(indices) >= actions.shape[-1]:
        raise ValueError("Smoothing indices must refer to real action dimensions.")
    selected = actions[..., indices].float()
    previous = torch.cat((selected[..., :1, :], selected[..., :-1, :]), dim=-2)
    following = torch.cat((selected[..., 1:, :], selected[..., -1:, :]), dim=-2)
    result = actions.clone()
    result[..., indices] = (0.25 * previous + 0.5 * selected + 0.25 * following).to(actions.dtype)
    return result


@dataclass
class AsyncInferenceConfig:
    # Request a new chunk once the current queue has at most this many ticks left.
    refill_steps: int = 30
    blend_steps: int = 8
    inference_timeout_s: float = 5.0
    smoothing_action_names: list[str] = field(default_factory=list)
    record_diagnostics: bool = True
    blend_mode: str = "linear"
    prefetch: bool = True
    rtc: RTCConfig = field(default_factory=RTCConfig)


class AsyncActionBuffer:
    """Schedule chunks from a backend and consume them by control tick."""

    uses_raw_observation = False

    def __init__(self, config, *, horizon, action_dim, action_names=()):
        if not 0 <= config.refill_steps <= horizon or not 0 <= config.blend_steps <= horizon:
            raise ValueError("refill_steps and blend_steps must lie within the action horizon.")
        if not np.isfinite(config.inference_timeout_s) or config.inference_timeout_s <= 0:
            raise ValueError("inference_timeout_s must be positive and finite.")
        if config.blend_mode not in {"linear", "conservative", "weighted_average", "average", "latest_only"}:
            raise ValueError(f"Unknown blend_mode: {config.blend_mode}")
        self.smoothing_indices = [list(action_names).index(name) for name in config.smoothing_action_names]
        self.prefetch = config.prefetch
        self.config = config
        self.action_dim = action_dim
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="async-inference")
        self.pending: Future | None = None
        self.request_tick = 0
        self.request_time = 0.0
        self.chunk = np.empty((0, action_dim), dtype=np.float32)
        self.chunk_start = 0
        self.stale = False
        self.reset_next = True
        self.events: list[dict] = []

    def invalidate(self):
        """Drop buffered actions immediately without waiting for a running prediction."""
        self.chunk = self.chunk[:0]
        self.reset_next = True
        if self.pending is not None:
            if self.pending.cancel():
                self.pending = None
            else:
                self.stale = True
        self.events.clear()

    def drain_events(self):
        events, self.events = self.events, []
        return events

    def remaining(self, tick):
        return max(0, self.chunk_start + len(self.chunk) - tick) if len(self.chunk) else 0

    def close(self, *, wait=True):
        self.worker.shutdown(wait=wait, cancel_futures=True)

    def _predict(self, observation, reset):
        raise NotImplementedError

    def _submit_prediction(self, observation):
        return self.worker.submit(self._predict, observation, self.reset_next)

    def _smooth(self, actions):
        if self.smoothing_indices:
            return smooth_action_chunk(torch.from_numpy(actions), self.smoothing_indices).numpy()
        return actions

    def _accept(self, tick):
        actions, completed_at = self.pending.result()
        self.pending = None
        if actions.ndim != 2 or actions.shape[1] != self.action_dim or not np.isfinite(actions).all():
            raise ValueError(f"Invalid action chunk with shape {actions.shape}.")
        if completed_at - self.request_time > self.config.inference_timeout_s:
            raise TimeoutError("Policy inference exceeded its deadline.")
        expired = tick - self.request_tick
        fresh = self._smooth(actions)[expired:].copy()
        event = {
            "request_tick": self.request_tick, "inference_ms": (completed_at - self.request_time) * 1000,
            "expired_steps": expired, "blend_steps": 0, "available_steps": len(fresh),
        }
        self.events.append(event)
        if len(fresh) == 0:
            logger.warning("Discarded expired Action chunk (%d ticks old).", expired)
            return False
        old = self.chunk[max(0, tick - self.chunk_start) :]
        overlap = min(len(old), len(fresh), self.config.blend_steps)
        event["blend_steps"] = overlap
        if overlap:
            weight = np.arange(1, overlap + 1, dtype=np.float32)[:, None] / overlap
            if self.config.blend_mode != "linear":
                from lerobot.async_inference.configs import get_aggregate_function

                weight = get_aggregate_function(self.config.blend_mode)(0.0, 1.0)
            fresh[:overlap] = (1 - weight) * old[:overlap] + weight * fresh[:overlap]
        self.chunk = fresh
        self.chunk_start = tick
        logger.info(
            "Action chunk: %.0f ms inference, %d expired, %d blended, %d available",
            (completed_at - self.request_time) * 1000, expired, overlap, len(fresh),
        )
        return True

    def step(self, observation, tick):
        """Return this tick's target or None if no current target is available."""
        if not self.prefetch:
            if not len(self.chunk):
                self.request_tick = tick
                self.request_time = perf_counter()
                actions, completed = self._predict(dict(observation), self.reset_next)
                if completed - self.request_time > self.config.inference_timeout_s:
                    raise TimeoutError("Policy inference exceeded its deadline.")
                if actions.ndim != 2 or actions.shape[1] != self.action_dim or not len(actions) or not np.isfinite(actions).all():
                    raise ValueError("Invalid synchronous action chunk.")
                self.chunk = self._smooth(actions)
                self.reset_next = False
                self.events.append({"request_tick": tick, "inference_ms": (completed - self.request_time) * 1000,
                                    "expired_steps": 0, "blend_steps": 0, "available_steps": len(actions)})
            self.chunk_start = tick + 1
            action, self.chunk = self.chunk[0], self.chunk[1:]
            return action
        if self.pending is not None:
            if self.pending.done():
                if self.stale:
                    self.pending = None
                    self.stale = False
                    self.events.append({"request_tick": self.request_tick, "invalidated": True})
                else:
                    self._accept(tick)
            elif perf_counter() - self.request_time > self.config.inference_timeout_s:
                raise TimeoutError("Policy inference worker timed out.")

        offset = tick - self.chunk_start
        remaining = self.remaining(tick)
        if self.pending is None and remaining <= self.config.refill_steps:
            snapshot = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in observation.items()}
            self.request_tick = tick
            self.request_time = perf_counter()
            self.pending = self._submit_prediction(snapshot)
            self.reset_next = False
        return self.chunk[offset] if 0 <= offset < len(self.chunk) else None
