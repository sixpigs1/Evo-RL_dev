"""Run one policy chunk prediction in the background and blend aligned targets."""

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from time import perf_counter

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class AsyncInferenceConfig:
    # Request a new chunk once the current queue has at most this many ticks left.
    refill_steps: int = 30
    blend_steps: int = 8
    inference_timeout_s: float = 5.0


class AsyncActionBuffer:
    """Schedule chunks from a backend and consume them by control tick."""

    uses_raw_observation = False

    def __init__(self, config, *, horizon, action_dim):
        if not 1 <= config.blend_steps <= config.refill_steps < horizon:
            raise ValueError("Require 1 <= blend_steps <= refill_steps < action horizon.")
        if not np.isfinite(config.inference_timeout_s) or config.inference_timeout_s <= 0:
            raise ValueError("inference_timeout_s must be positive and finite.")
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

    def _accept(self, tick):
        actions, completed_at = self.pending.result()
        self.pending = None
        if actions.ndim != 2 or actions.shape[1] != self.action_dim or not np.isfinite(actions).all():
            raise ValueError(f"Invalid action chunk with shape {actions.shape}.")
        if completed_at - self.request_time > self.config.inference_timeout_s:
            raise TimeoutError("Policy inference exceeded its deadline.")
        expired = tick - self.request_tick
        fresh = actions[expired:].copy()
        event = {
            "request_tick": self.request_tick, "inference_ms": (completed_at - self.request_time) * 1000,
            "expired_steps": expired, "blend_steps": 0, "available_steps": len(fresh),
        }
        self.events.append(event)
        if len(fresh) == 0:
            logger.warning("Discarded expired Action chunk (%d ticks old).", expired)
            return
        old = self.chunk[max(0, tick - self.chunk_start) :]
        overlap = min(len(old), len(fresh), self.config.blend_steps)
        event["blend_steps"] = overlap
        if overlap:
            weight = np.arange(1, overlap + 1, dtype=np.float32)[:, None] / overlap
            fresh[:overlap] = (1 - weight) * old[:overlap] + weight * fresh[:overlap]
        self.chunk = fresh
        self.chunk_start = tick
        logger.info(
            "Action chunk: %.0f ms inference, %d expired, %d blended, %d available",
            (completed_at - self.request_time) * 1000, expired, overlap, len(fresh),
        )

    def step(self, observation, tick):
        """Return this tick's target or None if no current target is available."""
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
        remaining = len(self.chunk) - offset
        if self.pending is None and remaining <= self.config.refill_steps:
            snapshot = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in observation.items()}
            self.request_tick = tick
            self.request_time = perf_counter()
            self.pending = self.worker.submit(self._predict, snapshot, self.reset_next)
            self.reset_next = False
        return self.chunk[offset] if 0 <= offset < len(self.chunk) else None
