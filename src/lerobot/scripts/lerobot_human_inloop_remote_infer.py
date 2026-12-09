#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

"""通过远端 async policy server 做 human-in-loop 真机推理。

这个脚本只负责真机控制与远端推理，不创建 LeRobotDataset，也不保存任何帧。
"""

import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pprint import pformat
from typing import Any, TypeVar

import rerun as rr

from lerobot.async_inference.configs import get_aggregate_function
from lerobot.async_inference.remote_chunk_backend import RemotePolicyActionClient
from lerobot.policies.action_chunk_buffer import AsyncInferenceConfig
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.configs import parser
from lerobot.processor import RobotAction, make_default_processors
from lerobot.robots import (  # noqa: F401
    Robot,
    RobotConfig,
    bi_openarm_follower,
    bi_piper_follower,
    bi_so_follower,
    earthrover_mini_plus,
    hope_jr,
    koch_follower,
    make_robot_from_config,
    omx_follower,
    openarm_follower,
    piper_follower,
    reachy2,
    so_follower,
    unitree_g1 as unitree_g1_robot,
)
from lerobot.scripts.recording_hil import (
    INTERVENTION_STATE_ACTIVE,
    INTERVENTION_STATE_POLICY,
    INTERVENTION_STATE_RELEASE,
    ACPInferenceConfig,
    PolicySyncDualArmExecutor,
)
from lerobot.teleoperators import (  # noqa: F401
    Teleoperator,
    TeleoperatorConfig,
    bi_openarm_leader,
    bi_piper_leader,
    bi_so_leader,
    homunculus,
    koch_leader,
    make_teleoperator_from_config,
    omx_leader,
    openarm_leader,
    piper_leader,
    reachy2_teleoperator,
    so_leader,
    unitree_g1,
)
from lerobot.utils.control_utils import init_keyboard_listener, sanity_check_bimanual_piper_pair
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import init_logging, log_say
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data

T = TypeVar("T")

SUPPORTED_REMOTE_INFERENCE_MODES = {
    "action_chunk",
    "select_action",
    "select_action_buffered",
    "select_action_buffered_async",
}


@dataclass
class HumanInloopRemoteInferConfig:
    """远端 HIL 纯推理配置，保留 robot/teleop 控制项，移除 dataset 录制项。"""

    robot: RobotConfig
    pretrained_name_or_path: str
    policy_type: str = "pi05"
    task: str = ""
    server_address: str = "localhost:8080"
    actions_per_chunk: int = 50
    policy_device: str = "cuda"
    client_device: str = "cpu"
    inference_mode: str = "select_action_buffered"
    chunk_size_threshold: float = 0.5
    aggregate_fn_name: str = "conservative"
    async_inference: AsyncInferenceConfig = field(default_factory=AsyncInferenceConfig)
    rename_map: dict[str, str] = field(default_factory=dict)
    fps: int = 30
    control_time_s: float | None = None
    teleop: TeleoperatorConfig | None = None
    display_data: bool = False
    display_ip: str | None = None
    display_port: int | None = None
    display_compressed_images: bool = False
    play_sounds: bool = True
    policy_sync_to_teleop: bool = True
    policy_sync_parallel: bool = True
    intervention_state_machine_enabled: bool = True
    intervention_toggle_key: str = "i"
    acp_inference: ACPInferenceConfig = field(default_factory=ACPInferenceConfig)
    communication_retry_timeout_s: float = 2.0
    communication_retry_interval_s: float = 0.1
    debug_log_queue_size: bool = False

    def __post_init__(self):
        """校验远端推理所需的最小配置，避免真机启动后才报错。"""
        self.acp_inference.validate()
        if self.teleop is None:
            raise ValueError("`lerobot-human-inloop-remote-infer` requires `teleop` config.")
        if not self.pretrained_name_or_path:
            raise ValueError("`pretrained_name_or_path` cannot be empty.")
        if self.actions_per_chunk <= 0:
            raise ValueError("`actions_per_chunk` must be positive.")
        if self.inference_mode not in SUPPORTED_REMOTE_INFERENCE_MODES:
            raise ValueError(
                f"`inference_mode` must be one of {sorted(SUPPORTED_REMOTE_INFERENCE_MODES)}, "
                f"got {self.inference_mode!r}."
            )
        if self.chunk_size_threshold < 0 or self.chunk_size_threshold > 1:
            raise ValueError("`chunk_size_threshold` must be between 0 and 1.")
        get_aggregate_function(self.aggregate_fn_name)
        if self.inference_mode != "action_chunk":
            self.async_inference.refill_steps = int(self.actions_per_chunk * self.chunk_size_threshold)
            self.async_inference.blend_steps = self.actions_per_chunk
            self.async_inference.blend_mode = self.aggregate_fn_name
        if self.fps <= 0:
            raise ValueError("`fps` must be positive.")
        if not self.intervention_toggle_key or len(self.intervention_toggle_key) != 1:
            raise ValueError("`intervention_toggle_key` must be a single character.")
        if self.communication_retry_timeout_s < 0:
            raise ValueError("`communication_retry_timeout_s` must be >= 0.")
        if self.communication_retry_interval_s <= 0:
            raise ValueError("`communication_retry_interval_s` must be > 0.")

    @property
    def environment_dt(self) -> float:
        """返回单个控制周期的秒数。"""
        return 1 / self.fps


def _run_with_connection_retry(
    action_name: str,
    fn: Callable[[], T],
    timeout_s: float,
    interval_s: float,
) -> T:
    """对真机通信调用做短暂重试，降低串口/相机瞬时错误的影响。"""
    # 真机串口/相机偶发抖动时短暂重试，避免一次瞬时通信错误直接中断推理。
    deadline_t = time.perf_counter() + timeout_s
    first_error: ConnectionError | None = None
    while True:
        try:
            return fn()
        except ConnectionError as error:
            if first_error is None:
                first_error = error
                logging.warning(
                    "%s failed with transient communication error; retrying for up to %.2fs (%s)",
                    action_name,
                    timeout_s,
                    error,
                )
            if timeout_s <= 0.0 or time.perf_counter() >= deadline_t:
                raise
            time.sleep(min(interval_s, max(deadline_t - time.perf_counter(), 0.0)))


def _set_teleop_manual_control(teleop: Teleoperator | None, enabled: bool) -> None:
    """切换 leader arm 是否允许人工拖动。"""
    # SO leader 支持 manual_control 时，policy 模式下关闭手动回驱，人工接管时再打开。
    if teleop is not None and hasattr(teleop, "set_manual_control"):
        teleop.set_manual_control(enabled)


def _remote_human_inloop_loop(
    *,
    cfg: HumanInloopRemoteInferConfig,
    robot: Robot,
    teleop: Teleoperator | None,
    remote_client: RemotePolicyActionClient,
    events: dict[str, Any],
    policy_sync_executor: PolicySyncDualArmExecutor | None,
    display_compressed_images: bool,
) -> None:
    """执行不写数据集的 HIL 控制循环。"""
    teleop_action_processor, robot_action_processor, robot_observation_processor = make_default_processors()
    has_teleop = teleop is not None
    intervention_enabled = cfg.intervention_state_machine_enabled and has_teleop
    intervention_state = INTERVENTION_STATE_POLICY
    last_teleop_action: RobotAction | None = None
    task = cfg.task
    logging.info(
        "Remote inference task text:\n%s\nACP inference: enable=%s use_cfg=%s "
        "cfg_beta=%s",
        task,
        cfg.acp_inference.enable,
        cfg.acp_inference.use_cfg,
        cfg.acp_inference.cfg_beta,
    )
    start_t = time.perf_counter()
    tick = -1

    if intervention_enabled:
        _set_teleop_manual_control(teleop, False)

    while not events["stop_recording"]:
        loop_start = time.perf_counter()
        if cfg.control_time_s is not None and loop_start - start_t >= cfg.control_time_s:
            break
        if events["exit_early"]:
            events["exit_early"] = False
            break

        if events.get("toggle_intervention", False):
            events["toggle_intervention"] = False
            if intervention_enabled:
                if intervention_state == INTERVENTION_STATE_POLICY:
                    remote_client.invalidate()
                    _set_teleop_manual_control(teleop, True)
                    intervention_state = INTERVENTION_STATE_ACTIVE
                    logging.info("Intervention enabled: teleop actions override remote policy.")
                else:
                    _set_teleop_manual_control(teleop, False)
                    remote_client.invalidate()
                    intervention_state = INTERVENTION_STATE_RELEASE
                    logging.info("Intervention released: returning control to remote policy.")
            else:
                logging.info("Intervention toggle ignored because no teleoperator is configured.")

        obs = _run_with_connection_retry(
            "robot.get_observation",
            robot.get_observation,
            cfg.communication_retry_timeout_s,
            cfg.communication_retry_interval_s,
        )
        obs_processed = robot_observation_processor(obs)

        act_processed_policy = None
        if not (intervention_enabled and intervention_state == INTERVENTION_STATE_ACTIVE):
            # 远端服务端内部按原版 preprocessor -> select_action -> postprocessor 执行。
            tick = max(tick + 1, int((time.perf_counter() - start_t) * cfg.fps))
            target = remote_client.step(obs_processed, tick)
            remote_client.drain_events()
            if cfg.debug_log_queue_size:
                logging.info("Remaining actions: %d", remote_client.remaining(tick + 1))
            if target is not None:
                act_processed_policy = dict(zip(remote_client.names, map(float, target), strict=True))

        act_processed_teleop = None
        if has_teleop:
            teleop_action = _run_with_connection_retry(
                "teleop.get_action",
                teleop.get_action,
                cfg.communication_retry_timeout_s,
                cfg.communication_retry_interval_s,
            )
            act_processed_teleop = teleop_action_processor((teleop_action, obs))
            last_teleop_action = act_processed_teleop

        if intervention_enabled and intervention_state == INTERVENTION_STATE_ACTIVE:
            action_values = act_processed_teleop or last_teleop_action
        else:
            # Policy buffer starvation is not a request for manual takeover.
            # Leave the follower's last commanded target in place while waiting;
            # only an explicit intervention may send the leader's pose.
            action_values = act_processed_policy

        if events["stop_recording"] or events["exit_early"] or events.get("toggle_intervention", False):
            continue
        if action_values is None:
            precise_sleep(max(cfg.environment_dt - (time.perf_counter() - loop_start), 0.0))
            continue

        robot_action_to_send = robot_action_processor((action_values, obs))
        selected_from_policy = act_processed_policy is not None and action_values is act_processed_policy
        if policy_sync_executor is not None and selected_from_policy:
            _sent_action = _run_with_connection_retry(
                "policy_sync_executor.send_action",
                lambda robot_action_to_send=robot_action_to_send: policy_sync_executor.send_action(
                    robot_action_to_send
                ),
                cfg.communication_retry_timeout_s,
                cfg.communication_retry_interval_s,
            )
        else:
            _sent_action = _run_with_connection_retry(
                "robot.send_action",
                lambda robot_action_to_send=robot_action_to_send: robot.send_action(robot_action_to_send),
                cfg.communication_retry_timeout_s,
                cfg.communication_retry_interval_s,
            )

        if cfg.display_data:
            log_rerun_data(
                observation=obs_processed,
                action=action_values,
                compress_images=display_compressed_images,
            )

        if intervention_state == INTERVENTION_STATE_RELEASE:
            intervention_state = INTERVENTION_STATE_POLICY
        precise_sleep(max(cfg.environment_dt - (time.perf_counter() - loop_start), 0.0))


@parser.wrap()
def human_inloop_remote_infer(cfg: HumanInloopRemoteInferConfig) -> None:
    """命令入口：连接 robot/teleop、启动远端客户端、运行纯推理 HIL 循环。"""
    init_logging()
    sanity_check_bimanual_piper_pair(cfg.robot, cfg.teleop)
    logging.info(pformat(asdict(cfg)))

    if cfg.display_data:
        init_rerun(session_name="human_inloop_remote_infer", ip=cfg.display_ip, port=cfg.display_port)
    display_compressed_images = (
        True
        if (cfg.display_data and cfg.display_ip is not None and cfg.display_port is not None)
        else cfg.display_compressed_images
    )

    robot = make_robot_from_config(cfg.robot)
    teleop = make_teleoperator_from_config(cfg.teleop) if cfg.teleop is not None else None
    remote_client: RemotePolicyActionClient | None = None
    policy_sync_executor: PolicySyncDualArmExecutor | None = None
    listener = None

    try:
        robot.connect()
        if teleop is not None:
            teleop.connect()
        if cfg.policy_sync_to_teleop:
            if teleop is None:
                raise ValueError("`policy_sync_to_teleop=true` requires `teleop` config.")
            # 复用 human-inloop-record 的同步逻辑，让 policy 动作同时回驱 leader arm，方便接管。
            policy_sync_executor = PolicySyncDualArmExecutor(
                robot=robot,
                teleop=teleop,
                parallel_dispatch=cfg.policy_sync_parallel,
            )

        remote_client = RemotePolicyActionClient(cfg, robot, len(robot.action_features))

        listener, events = init_keyboard_listener(intervention_toggle_key=cfg.intervention_toggle_key)
        logging.info(
            "Human-in-loop remote inference is running. Press '%s' to toggle takeover, right arrow to "
            "exit current loop, Esc to stop.",
            cfg.intervention_toggle_key,
        )
        _remote_human_inloop_loop(
            cfg=cfg,
            robot=robot,
            teleop=teleop,
            remote_client=remote_client,
            events=events,
            policy_sync_executor=policy_sync_executor,
            display_compressed_images=display_compressed_images,
        )
    except KeyboardInterrupt:
        pass
    finally:
        log_say("Stop human-in-loop remote inference", cfg.play_sounds, blocking=True)
        if remote_client is not None:
            remote_client.close(wait=False)
        if policy_sync_executor is not None:
            policy_sync_executor.shutdown()
        if listener and hasattr(listener, "stop"):
            listener.stop()
        if cfg.display_data:
            rr.rerun_shutdown()
        if teleop is not None and teleop.is_connected:
            teleop.disconnect()
        if robot.is_connected:
            robot.disconnect()
        log_say("Exiting", cfg.play_sounds)


def main():
    """注册第三方插件后交给 draccus/parser 解析 CLI 参数。"""
    register_third_party_plugins()
    human_inloop_remote_infer()


if __name__ == "__main__":
    main()
