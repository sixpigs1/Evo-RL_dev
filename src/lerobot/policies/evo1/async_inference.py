"""Compatibility import for existing Evo-1 controllers."""

from lerobot.policies.local_chunk_inference import LocalChunkInference as AsyncEvo1Inference

__all__ = ["AsyncEvo1Inference"]
