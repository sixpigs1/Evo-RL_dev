"""Run a Pi0.5 or RLT checkpoint without recording a dataset."""

import math
import os
import select
import sys
import termios
import time
import tty
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import torch

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.configs import parser
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.utils import build_dataset_frame, hw_to_dataset_features
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.utils import make_robot_action
from lerobot.robots import RobotConfig, bi_so_follower, make_robot_from_config, so_follower  # noqa: F401
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.control_utils import predict_action

from .policies.action_coordinates import bind_chunk_postprocessor


@dataclass
class DeployConfig:
    robot: RobotConfig
    task: str
    policy: PreTrainedConfig | None = None
    rtc: RTCConfig | None = None
    fps: int = 30
    duration: float = 10  # Seconds after connection. Use 0 to run until Ctrl+C.
    dry_run: bool = False
    rename_map: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        path = parser.get_path_arg("policy")
        if not path:
            raise ValueError("Provide --policy.path")
        self.policy = PreTrainedConfig.from_pretrained(path, cli_overrides=parser.get_cli_overrides("policy"))
        self.policy.pretrained_path = Path(path)

    @classmethod
    def __get_path_fields__(cls):
        return ["policy"]


@contextmanager
def _manual_phase_keyboard():
    fd = sys.stdin.fileno()
    original_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield fd
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, original_settings)


@parser.wrap()
def main(cfg: DeployConfig):
    if cfg.fps <= 0:
        raise ValueError("FPS must be positive")
    if not math.isfinite(cfg.duration) or cfg.duration < 0:
        raise ValueError("Duration must be a nonnegative number of seconds (0 runs until Ctrl+C)")
    robot = make_robot_from_config(cfg.robot)
    features = {
        **hw_to_dataset_features(robot.observation_features, OBS_STR, use_video=False),
        **hw_to_dataset_features(robot.action_features, ACTION, use_video=False),
    }
    expected = cfg.policy.output_features.get(ACTION)
    if expected is not None and expected.shape != (len(features[ACTION]["names"]),):
        raise ValueError("Robot action dimension differs from the policy checkpoint")
    cameras = {key for key in features if key.startswith("observation.images.")}
    mapped_cameras = {cfg.rename_map.get(key, key) for key in cameras}
    if len(mapped_cameras) != len(cameras):
        raise ValueError("Multiple robot cameras map to the same policy camera")
    if not cfg.policy.image_features.keys() <= mapped_cameras:
        raise ValueError(f"Checkpoint cameras are unavailable: {sorted(cfg.policy.image_features.keys() - mapped_cameras)}")
    declared_names = getattr(cfg.policy, "action_feature_names", None)
    if declared_names and list(declared_names) != features[ACTION]["names"]:
        raise ValueError("Checkpoint action order differs from robot action order")
    print("Robot cameras:", sorted(cameras))
    print("Mapped policy cameras:", sorted(mapped_cameras))
    if isinstance(robot, bi_so_follower.BiSOFollower):
        print("Use degrees (left, right):", cfg.robot.left_arm_config.use_degrees, cfg.robot.right_arm_config.use_degrees)
    elif hasattr(cfg.robot, "use_degrees"):
        print("Use degrees:", cfg.robot.use_degrees)
    print("Robot action order:", features[ACTION]["names"])
    if cfg.dry_run:
        return

    manual_phase = getattr(cfg.policy, "phase_mode", None) == "manual"
    if manual_phase and not sys.stdin.isatty():
        raise ValueError("Manual phase switching requires an interactive terminal (use ssh -t over SSH)")

    policy = make_policy(cfg.policy, ds_meta=SimpleNamespace(features=features), rename_map=cfg.rename_map)
    pre, post = make_pre_post_processors(
        cfg.policy,
        pretrained_path=cfg.policy.pretrained_path,
        preprocessor_overrides={
            "device_processor": {"device": cfg.policy.device},
            "rename_observations_processor": {"rename_map": cfg.rename_map},
        },
    )
    pre, post = bind_chunk_postprocessor(policy, pre, post)
    if cfg.rtc is not None and cfg.rtc.enabled:
        if not hasattr(policy, "configure_rtc"):
            raise ValueError("Use an rlt_ac checkpoint for RTC")
        policy.configure_rtc(cfg.rtc, fps=cfg.fps)
    device = torch.device(cfg.policy.device)
    policy.eval()
    if manual_phase:
        policy.set_vla_mode()
    rl_active = False
    try:
        robot.connect()
        with (_manual_phase_keyboard() if manual_phase else nullcontext()) as keyboard:
            if manual_phase:
                print("Manual phase: VLA. Press R to switch between VLA and RLT Actor. Ctrl+C stops.", flush=True)
            deadline = time.monotonic() + cfg.duration if cfg.duration else None
            while deadline is None or time.monotonic() < deadline:
                tick = time.monotonic()
                if keyboard is not None and select.select([keyboard], [], [], 0)[0]:
                    keys = os.read(keyboard, 32).lower()
                    if keys.count(b"r") % 2:
                        rl_active = not rl_active
                        if rl_active:
                            policy.set_rl_mode()
                        else:
                            policy.set_vla_mode()
                        print(f"Manual phase: {'RLT Actor' if rl_active else 'VLA'}", flush=True)
                obs = build_dataset_frame(features, robot.get_observation(), prefix=OBS_STR)
                action = predict_action(obs, policy, device, pre, post, cfg.policy.use_amp, cfg.task, robot.name)
                if action.numel() != len(features[ACTION]["names"]) or not torch.isfinite(action).all():
                    raise ValueError("Invalid policy action")
                robot.send_action(make_robot_action(action, features))
                time.sleep(max(0, 1 / cfg.fps - (time.monotonic() - tick)))
    except KeyboardInterrupt:
        pass
    finally:
        try:
            policy.reset()
        finally:
            if robot.is_connected:
                robot.disconnect()
            elif isinstance(robot, bi_so_follower.BiSOFollower):
                for arm in (robot.left_arm, robot.right_arm):
                    if arm.is_connected:
                        arm.disconnect()
