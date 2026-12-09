"""Record HIL data using an independent remote policy server."""

import math
from dataclasses import dataclass
from pathlib import Path

from lerobot.configs import parser
from lerobot.scripts.lerobot_human_inloop_record import _HumanInloopFailureResetController
from lerobot.async_inference.remote_chunk_backend import RemotePolicyActionClient
from lerobot.scripts.lerobot_record import RecordConfig, record
from lerobot.utils.import_utils import register_third_party_plugins


@dataclass
class HumanInloopRemoteRecordConfig(RecordConfig):
    pretrained_name_or_path: str = ""
    policy_type: str = "evo1"
    server_address: str = "127.0.0.1:8080"
    actions_per_chunk: int = 50
    policy_device: str = "cuda"

    inference_mode: str = "action_chunk"
    chunk_size_threshold: float = 0.5
    aggregate_fn_name: str = "conservative"

    def __post_init__(self):
        super().__post_init__()
        if self.policy is not None or self.async_policy_inference:
            raise ValueError("Choose one local or remote policy backend.")
        if self.teleop is None:
            raise ValueError("Remote HIL recording requires a teleoperator.")
        if self.inference_mode not in {"action_chunk", "select_action", "select_action_buffered", "select_action_buffered_async"}:
            raise ValueError(f"Unsupported inference mode: {self.inference_mode}")
        if self.actions_per_chunk <= 0 or not 0 <= self.chunk_size_threshold <= 1:
            raise ValueError("Expected a positive chunk size and a threshold in [0, 1].")
        if self.inference_mode != "action_chunk":
            self.async_inference.refill_steps = int(self.actions_per_chunk * self.chunk_size_threshold)
            self.async_inference.blend_steps = self.actions_per_chunk
            self.async_inference.blend_mode = self.aggregate_fn_name
        if not self.pretrained_name_or_path or not self.server_address:
            raise ValueError("Set the server address and checkpoint path on the server.")
        if not math.isfinite(self.async_inference.inference_timeout_s) or self.async_inference.inference_timeout_s <= 0:
            raise ValueError("inference_timeout_s must be positive and finite.")


@parser.wrap()
def human_inloop_remote_record(cfg: HumanInloopRemoteRecordConfig):
    cfg.policy_sync_to_teleop = True
    cfg.intervention_state_machine_enabled = True
    cfg.enable_episode_outcome_labeling = True
    cfg.default_episode_success = "failure"
    cfg.enable_collector_policy_id = True
    if cfg.collector_policy_id_policy is None:
        path = Path(cfg.pretrained_name_or_path)
        name = path.parent.name if path.name == "pretrained_model" else path.name
        cfg.collector_policy_id_policy = f"remote/{cfg.policy_type}/{name}"
    reset = _HumanInloopFailureResetController(cfg)
    cfg._on_record_connected = reset.on_record_connected
    cfg._on_record_episode_outcome = reset.on_episode_outcome
    cfg._build_policy_runtime = lambda robot, action_dim: RemotePolicyActionClient(cfg, robot, action_dim)
    return record.__wrapped__(cfg)


def main():
    register_third_party_plugins()
    human_inloop_remote_record()


if __name__ == "__main__":
    main()
