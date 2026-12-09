"""Bind action postprocessing to the observation that generated each chunk."""

from lerobot.processor.normalize_processor import NormalizerProcessorStep
from lerobot.processor.relative_action_processor import (
    AbsoluteActionsProcessorStep,
    RelativeActionsProcessorStep,
    shift,
)

ANCHOR_STATE = "rlt.action_anchor_state"


def bind_chunk_postprocessor(policy, preprocessor, postprocessor):
    absolute = next(
        (step for step in postprocessor.steps if isinstance(step, AbsoluteActionsProcessorStep) and step.enabled),
        None,
    )
    if absolute is None:
        return preprocessor, postprocessor

    relative = next(
        (step for step in preprocessor.steps if isinstance(step, RelativeActionsProcessorStep)),
        None,
    )
    if relative is None:
        raise ValueError("Relative-action checkpoint has no matching input processor")

    def preprocess(batch):
        processed = preprocessor(batch)
        processed[ANCHOR_STATE] = relative.last_state
        return processed

    def postprocess(chunk, batch):
        token = absolute.anchor.set(batch[ANCHOR_STATE])
        try:
            return postprocessor(chunk)
        finally:
            absolute.anchor.reset(token)

    def rebase(actions, previous, current):
        normalizer = next(
            (step for step in preprocessor.steps if isinstance(step, NormalizerProcessorStep)), None
        )
        actions = actions.unsqueeze(0)
        if normalizer is not None:
            actions = normalizer._normalize_action(actions, inverse=True)
        displacement = current.to(actions) - previous.to(actions)
        actions = shift(actions, displacement, relative.mask(actions.shape[-1]), -1)
        if normalizer is not None:
            actions = normalizer._normalize_action(actions, inverse=False)
        return actions.squeeze(0)

    policy._rlt_postprocess_chunk = postprocess
    policy._rlt_rebase_actions = rebase
    return preprocess, lambda action: action.cpu()
