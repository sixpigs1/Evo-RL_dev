"""Atomic metadata/checkpoints, local provenance, and resumable metric streams."""

import hashlib
import importlib.metadata
import json
import os
import pickle
import random
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def artifact(path):
    path = Path(os.path.abspath(path))

    def checksum(entry, ancestors):
        real = entry.resolve()
        if real in ancestors:
            raise ValueError(f"Artifact symlink cycle: {entry}")
        if not entry.exists():
            raise ValueError(f"Missing artifact: {entry}")
        if entry.is_symlink():
            return digest({"link": os.readlink(entry), "contents": checksum(real, ancestors)})
        if entry.is_file():
            return file_hash(entry)
        return digest(
            [(child.name, checksum(child, ancestors | {real})) for child in sorted(entry.iterdir())]
        )

    return {"path": str(path), "sha256": checksum(path, set())}


def atomic_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path, value):
    atomic_bytes(
        path,
        (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(),
    )


def save_checkpoint(path, state):
    payload = pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
    atomic_bytes(path, hashlib.sha256(payload).hexdigest().encode() + b"\n" + payload)


def load_checkpoint(path):
    """Load ONLY trusted, locally produced checkpoints; pickle can execute code."""
    checksum, payload = Path(path).read_bytes().split(b"\n", 1)
    if hashlib.sha256(payload).hexdigest().encode() != checksum:
        raise ValueError("Checkpoint integrity check failed")
    return pickle.loads(payload)


def rng_state():
    state = {"python": random.getstate(), "numpy": np.random.get_state()}
    torch = sys.modules.get("torch")
    if torch is not None:
        state["torch"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if "torch" in state:
        import torch

        torch.set_rng_state(state["torch"])
        if "cuda" in state:
            if not torch.cuda.is_available():
                raise ValueError("CUDA RNG checkpoint requires a CUDA runtime")
            torch.cuda.set_rng_state_all(state["cuda"])


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    if "torch" in sys.modules:
        sys.modules["torch"].manual_seed(seed)


def git_provenance(directory, ignored_directory=None):
    def git(*args):
        return subprocess.run(["git", *args], cwd=directory, check=True, capture_output=True).stdout

    try:
        root = Path(git("rev-parse", "--show-toplevel").decode().strip())
        diff = git("diff", "--binary", "HEAD")
        untracked = []
        for name in git("ls-files", "--others", "--exclude-standard", "-z").decode().split("\0"):
            path = root / name
            if (
                not name
                or not path.is_file()
                or (ignored_directory and path.is_relative_to(ignored_directory))
            ):
                continue
            if path.suffix in {".py", ".json", ".toml", ".yaml", ".yml", ".md"}:
                untracked.append([name, file_hash(path)])
        return {
            "root": str(root),
            "commit": git("rev-parse", "HEAD").decode().strip(),
            "diff_sha256": hashlib.sha256(diff).hexdigest(),
            "untracked_sources": untracked,
        }
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"root": str(Path(directory).resolve()), "commit": None}


def installed_packages():
    return dict(
        sorted(
            (distribution.metadata["Name"], distribution.version)
            for distribution in importlib.metadata.distributions()
            if distribution.metadata["Name"]
        )
    )


class RunLock:
    def __init__(self, directory):
        self.path = Path(directory) / ".run.lock"

    def __enter__(self):
        if self.path.exists():
            owner = json.loads(self.path.read_text())
            if owner["host"] != socket.gethostname():
                raise RuntimeError(
                    "Run is locked on another host; verify it has stopped before removing .run.lock"
                )
            try:
                os.kill(owner["pid"], 0)
            except ProcessLookupError:
                self.path.unlink()
            else:
                raise RuntimeError("Run is already active")
        with self.path.open("x") as stream:
            json.dump({"pid": os.getpid(), "host": socket.gethostname()}, stream)
        return self

    def __exit__(self, *_):
        self.path.unlink(missing_ok=True)


class Metrics:
    def __init__(self, path, checkpoint=None):
        self.path = Path(path)
        if checkpoint:
            length = checkpoint["metrics_bytes"]
            payload = self.path.read_bytes() if self.path.exists() else b""
            if (
                len(payload) < length
                or hashlib.sha256(payload[:length]).hexdigest() != checkpoint["metrics_sha256"]
            ):
                raise ValueError("Metrics before the checkpoint were modified or lost")
            with self.path.open("wb") as stream:
                stream.write(payload[:length])
        elif self.path.exists():
            # No checkpoint means no committed training/collection work.
            self.path.write_bytes(b"")

    def write(self, value):
        with self.path.open("ab") as stream:
            stream.write((canonical(value) + "\n").encode())

    def position(self):
        payload = self.path.read_bytes() if self.path.exists() else b""
        return {
            "metrics_bytes": len(payload),
            "metrics_sha256": hashlib.sha256(payload).hexdigest(),
        }
