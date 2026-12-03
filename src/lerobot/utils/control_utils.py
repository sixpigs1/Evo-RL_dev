# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

########################################################################################
# Utilities
########################################################################################


import logging
import os
import select
import sys
import termios
import threading
import time
import tty
from collections.abc import Callable
from contextlib import nullcontext
from copy import copy
from functools import cache
from typing import Any

import numpy as np
import torch
from deepdiff import DeepDiff

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import DEFAULT_FEATURES
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.utils import prepare_observation_for_inference
from lerobot.processor import PolicyAction, PolicyProcessorPipeline
from lerobot.robots import Robot
from lerobot.utils.recording_annotations import EPISODE_FAILURE, EPISODE_SUCCESS

# Minimum interval (seconds) between consecutive intervention toggle presses.
INTERVENTION_TOGGLE_COOLDOWN_S = 0.5


@cache
def is_headless():
    """
    Detects if the Python script is running in a headless environment (e.g., without a display).

    This function attempts to import `pynput`, a library that requires a graphical environment.
    If the import fails, it assumes the environment is headless. The result is cached to avoid
    re-running the check.

    Returns:
        True if the environment is determined to be headless, False otherwise.
    """
    try:
        import pynput  # noqa

        return False
    except Exception as e:
        logging.info("pynput unavailable; using headless controls instead: %s", e)
        return True


class TTYKeyboardListener:
    """Read control keys directly from the current TTY for SSH/headless sessions."""

    def __init__(self, on_key: Callable[[str], None]):
        self._on_key = on_key
        self._fd = sys.stdin.fileno()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._old_attrs = None

    def start(self):
        self._old_attrs = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        self._thread = threading.Thread(target=self._run, name="tty-keyboard-listener", daemon=True)
        self._thread.start()

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        if self._old_attrs is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
            self._old_attrs = None

    def _run(self):
        while not self._stop_event.is_set():
            ready, _, _ = select.select([self._fd], [], [], 0.1)
            if not ready:
                continue

            try:
                key = self._read_key()
                if key is not None:
                    self._on_key(key)
            except Exception as e:
                logging.warning("TTY keyboard listener stopped after read error: %s", e)
                self._stop_event.set()

    def _read_key(self) -> str | None:
        chunk = os.read(self._fd, 1)
        if not chunk:
            return None

        if chunk == b"\x1b":
            sequence = bytearray(chunk)
            while True:
                ready, _, _ = select.select([self._fd], [], [], 0.01)
                if not ready:
                    break
                sequence.extend(os.read(self._fd, 1))
                last_byte = bytes(sequence[-1:])
                if len(sequence) >= 3 and last_byte in {b"A", b"B", b"C", b"D", b"~"}:
                    break

            sequence_bytes = bytes(sequence)
            if sequence_bytes in {b"\x1b[C", b"\x1bOC"}:
                return "RIGHT"
            if sequence_bytes in {b"\x1b[D", b"\x1bOD"}:
                return "LEFT"
            if sequence_bytes == b"\x1b":
                return "ESC"
            return None

        try:
            return chunk.decode("utf-8", errors="ignore")
        except Exception:
            return None


def predict_action(
    observation: dict[str, np.ndarray],
    policy: PreTrainedPolicy,
    device: torch.device,
    preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction],
    use_amp: bool,
    task: str | None = None,
    robot_type: str | None = None,
):
    """
    Performs a single-step inference to predict a robot action from an observation.

    This function encapsulates the full inference pipeline:
    1. Prepares the observation by converting it to PyTorch tensors and adding a batch dimension.
    2. Runs the preprocessor pipeline on the observation.
    3. Feeds the processed observation to the policy to get a raw action.
    4. Runs the postprocessor pipeline on the raw action.
    5. Formats the final action by removing the batch dimension and moving it to the CPU.

    Args:
        observation: A dictionary of NumPy arrays representing the robot's current observation.
        policy: The `PreTrainedPolicy` model to use for action prediction.
        device: The `torch.device` (e.g., 'cuda' or 'cpu') to run inference on.
        preprocessor: The `PolicyProcessorPipeline` for preprocessing observations.
        postprocessor: The `PolicyProcessorPipeline` for postprocessing actions.
        use_amp: A boolean to enable/disable Automatic Mixed Precision for CUDA inference.
        task: An optional string identifier for the task.
        robot_type: An optional string identifier for the robot type.

    Returns:
        A `torch.Tensor` containing the predicted action, ready for the robot.
    """
    observation = copy(observation)
    with (
        torch.inference_mode(),
        torch.autocast(device_type=device.type) if device.type == "cuda" and use_amp else nullcontext(),
    ):
        # Convert to pytorch format: channel first and float32 in [0,1] with batch dimension
        observation = prepare_observation_for_inference(observation, device, task, robot_type)
        observation = preprocessor(observation)

        # Compute the next action with the policy
        # based on the current observation
        action = policy.select_action(observation)

        action = postprocessor(action)

    return action


def init_keyboard_listener(
    intervention_toggle_key: str = "i",
    episode_success_key: str | None = None,
    episode_failure_key: str | None = None,
    *,
    critical_phase_toggle_key: str | None = None,
    cp_success_key: str | None = None,
    cp_failure_key: str | None = None,
    rl_phase_key: str | None = None,
    end_success_key: str | None = None,
    end_failure_key: str | None = None,
):
    """Use the same recording controls for a desktop keyboard and an SSH terminal."""
    events = {
        "exit_early": False,
        "rerecord_episode": False,
        "stop_recording": False,
        "toggle_intervention": False,
        "episode_outcome": None,
        "toggle_critical_phase": False,
        "cp_mark_success": False,
        "cp_mark_failure": False,
        "start_rl_phase": False,
        "end_phase_success": False,
        "end_phase_failure": False,
    }
    phase_bindings = {
        key.lower(): event
        for key, event in (
            (critical_phase_toggle_key, "toggle_critical_phase"),
            (cp_success_key, "cp_mark_success"),
            (cp_failure_key, "cp_mark_failure"),
            (rl_phase_key, "start_rl_phase"),
            (end_success_key, "end_phase_success"),
            (end_failure_key, "end_phase_failure"),
        )
        if key
    }
    episode_labels = {
        key.lower(): label
        for key, label in ((episode_success_key, EPISODE_SUCCESS), (episode_failure_key, EPISODE_FAILURE))
        if key
    }
    intervention_key = intervention_toggle_key.lower()
    last_intervention_time = -float("inf")

    def handle_key(key: str) -> None:
        nonlocal last_intervention_time
        key = key.lower() if len(key) == 1 else key
        if key == "RIGHT":
            events["exit_early"] = True
        elif key == "LEFT":
            events["rerecord_episode"] = True
            events["exit_early"] = True
        elif key == "ESC":
            events["stop_recording"] = True
            events["exit_early"] = True
        elif key == intervention_key:
            now = time.monotonic()
            if now - last_intervention_time >= INTERVENTION_TOGGLE_COOLDOWN_S:
                last_intervention_time = now
                events["toggle_intervention"] = True
        elif key in episode_labels:
            # S/F may also be configured as phase keys. The episode result wins.
            events["episode_outcome"] = episode_labels[key]
            events["exit_early"] = True
        elif key in phase_bindings:
            events[phase_bindings[key]] = True

    if not is_headless():
        from pynput import keyboard

        special_keys = {
            keyboard.Key.right: "RIGHT",
            keyboard.Key.left: "LEFT",
            keyboard.Key.esc: "ESC",
            keyboard.Key.space: " ",
        }

        def on_press(key):
            key_name = special_keys.get(key) or getattr(key, "char", None)
            if key_name:
                handle_key(key_name)

        listener = keyboard.Listener(on_press=on_press)
        listener.start()
        return listener, events

    if sys.stdin.isatty():
        listener = TTYKeyboardListener(handle_key)
        listener.start()
        logging.info("Using recording keys over the current terminal.")
        return listener, events

    logging.warning("Keyboard controls require a graphical session or an interactive terminal.")
    return None, events


def sanity_check_dataset_name(repo_id, policy_cfg):
    """
    Validates the dataset repository name against the presence of a policy configuration.

    This function enforces a naming convention: a dataset repository ID should start with "eval_"
    if and only if a policy configuration is provided for evaluation purposes.

    Args:
        repo_id: The Hugging Face Hub repository ID of the dataset.
        policy_cfg: The configuration object for the policy, or `None`.

    Raises:
        ValueError: If the naming convention is violated.
    """
    _, dataset_name = repo_id.split("/")
    # either repo_id doesnt start with "eval_" and there is no policy
    # or repo_id starts with "eval_" and there is a policy

    # Check if dataset_name starts with "eval_" but policy is missing
    if dataset_name.startswith("eval_") and policy_cfg is None:
        raise ValueError(
            f"Your dataset name begins with 'eval_' ({dataset_name}), but no policy is provided."
        )

    # Check if dataset_name does not start with "eval_" but policy is provided
    if not dataset_name.startswith("eval_") and policy_cfg is not None:
        raise ValueError(
            f"Your dataset name does not begin with 'eval_' ({dataset_name}), but a policy is provided ({policy_cfg.type})."
        )


def sanity_check_dataset_robot_compatibility(
    dataset: LeRobotDataset, robot: Robot, fps: int, features: dict
) -> None:
    """
    Checks if a dataset's metadata is compatible with the current robot and recording setup.

    This function compares key metadata fields (`robot_type`, `fps`, and `features`) from the
    dataset against the current configuration to ensure that appended data will be consistent.

    Args:
        dataset: The `LeRobotDataset` instance to check.
        robot: The `Robot` instance representing the current hardware setup.
        fps: The current recording frequency (frames per second).
        features: The dictionary of features for the current recording session.

    Raises:
        ValueError: If any of the checked metadata fields do not match.
    """
    fields = [
        ("robot_type", dataset.meta.robot_type, robot.robot_type),
        ("fps", dataset.fps, fps),
        ("features", dataset.features, {**features, **DEFAULT_FEATURES}),
    ]

    mismatches = []
    for field, dataset_value, present_value in fields:
        diff = DeepDiff(dataset_value, present_value, exclude_regex_paths=[r".*\['info'\]$"])
        if diff:
            mismatches.append(f"{field}: expected {present_value}, got {dataset_value}")

    if mismatches:
        raise ValueError(
            "Dataset metadata compatibility check failed with mismatches:\n" + "\n".join(mismatches)
        )


def sanity_check_bimanual_piper_pair(robot_cfg, teleop_cfg) -> None:
    """Ensure bimanual PiPER configs are not mixed between PiPER and PiPER-X variants."""
    if teleop_cfg is None:
        return

    robot_type = getattr(robot_cfg, "type", None)
    teleop_type = getattr(teleop_cfg, "type", None)
    expected_teleop_by_robot = {
        "bi_piper_follower": "bi_piper_leader",
        "bi_piperx_follower": "bi_piperx_leader",
    }
    expected_robot_by_teleop = {teleop: robot for robot, teleop in expected_teleop_by_robot.items()}

    if robot_type in expected_teleop_by_robot and teleop_type != expected_teleop_by_robot[robot_type]:
        expected = expected_teleop_by_robot[robot_type]
        raise ValueError(
            f"In bimanual PiPER mode, '{robot_type}' must be paired with '{expected}', got '{teleop_type}'."
        )
    if teleop_type in expected_robot_by_teleop and robot_type != expected_robot_by_teleop[teleop_type]:
        expected = expected_robot_by_teleop[teleop_type]
        raise ValueError(
            f"In bimanual PiPER mode, '{teleop_type}' must be paired with '{expected}', got '{robot_type}'."
        )
