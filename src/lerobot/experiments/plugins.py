"""Explicit module:factory loading; no edits to a central algorithm switch needed."""

import importlib
import inspect
from hashlib import sha256
from pathlib import Path

from .api import Algorithm, AlgorithmContext, AlgorithmMode


def load_factory(reference: str):
    if reference.count(":") != 1:
        raise ValueError("Plugin factory must be 'importable.module:factory'")
    module, name = reference.split(":")
    factory = getattr(importlib.import_module(module), name)
    if not callable(factory):
        raise TypeError(f"Plugin {reference} is not callable")
    return factory


def factory_fingerprint(reference: str) -> dict:
    factory = load_factory(reference)
    source = inspect.getsourcefile(factory)
    return {
        "factory": reference,
        "source": source,
        "sha256": sha256(Path(source).read_bytes()).hexdigest() if source else None,
    }


def make_algorithm(reference: str, context: AlgorithmContext) -> Algorithm:
    algorithm = load_factory(reference)(context)
    if not isinstance(algorithm, Algorithm):
        raise TypeError(f"{reference} must return an Algorithm")
    algorithm.mode = AlgorithmMode(algorithm.mode)
    return algorithm
