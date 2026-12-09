"""Pi0.5 action coordinate transforms for serialized processor pipelines."""

from contextvars import ContextVar
from dataclasses import dataclass, field

import torch

from lerobot.processor import pipeline as processor
from lerobot.processor.core import TransitionKey
from lerobot.utils.constants import OBS_STATE


def shift(action, state, mask, sign):
    width = len(mask)
    offset = state[..., :width].to(action) * action.new_tensor(mask)
    if action.ndim == 3:
        offset = offset.unsqueeze(-2)
    shifted = action.clone()
    shifted[..., :width] += sign * offset
    return shifted


@processor.ProcessorStepRegistry.register("delta_actions_processor")
@dataclass
class RelativeActionsProcessorStep(processor.ProcessorStep):
    enabled: bool = False
    exclude_joints: list[str] = field(default_factory=list)
    action_names: list[str] | None = None
    last_state: torch.Tensor | None = field(default=None, init=False, repr=False)

    def mask(self, width):
        excluded = [name.lower() for name in self.exclude_joints if name]
        names = list(self.action_names or [])[:width]
        names += [""] * (width - len(names))
        return [not any(token in name.lower() for token in excluded) for name in names]

    def __call__(self, transition):
        state = (transition.get(TransitionKey.OBSERVATION) or {}).get(OBS_STATE)
        if state is not None:
            self.last_state = state
        action = transition.get(TransitionKey.ACTION)
        if not self.enabled or state is None or action is None:
            return transition
        return {**transition, TransitionKey.ACTION: shift(action, state, self.mask(action.shape[-1]), -1)}

    def get_config(self):
        return dict(enabled=self.enabled, exclude_joints=self.exclude_joints, action_names=self.action_names)

    def transform_features(self, features):
        return features


@processor.ProcessorStepRegistry.register("absolute_actions_processor")
@dataclass
class AbsoluteActionsProcessorStep(processor.ProcessorStep):
    enabled: bool = False
    relative_step: RelativeActionsProcessorStep | None = None
    anchor: ContextVar = field(default_factory=lambda: ContextVar("action_anchor", default=None), init=False, repr=False)

    def __call__(self, transition):
        action = transition.get(TransitionKey.ACTION)
        if not self.enabled or action is None:
            return transition
        relative = self.relative_step
        state = self.anchor.get()
        if state is None and relative is not None:
            state = relative.last_state
        if relative is None or state is None:
            raise RuntimeError("Absolute action conversion requires the current Pi0.5 reference state")
        return {
            **transition,
            TransitionKey.ACTION: shift(action, state, relative.mask(action.shape[-1]), 1),
        }

    def get_config(self):
        return {"enabled": self.enabled}

    def transform_features(self, features):
        return features


def reconnect_action_processors(preprocessor, postprocessor):
    relative = next((step for step in preprocessor.steps if isinstance(step, RelativeActionsProcessorStep)), None)
    for step in postprocessor.steps:
        if isinstance(step, AbsoluteActionsProcessorStep):
            step.relative_step = relative
