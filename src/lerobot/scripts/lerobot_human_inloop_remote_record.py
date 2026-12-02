"""Record HIL data using an independent remote Evo-1 policy server."""

import math
from dataclasses import dataclass
from pathlib import Path

from lerobot.configs import parser
from lerobot.scripts.lerobot_human_inloop_record import _HumanInloopFailureResetController
from lerobot.scripts.lerobot_human_inloop_remote_infer import RemotePolicyActionClient
from lerobot.scripts.lerobot_record import RecordConfig, record
from lerobot.utils.import_utils import register_third_party_plugins


@dataclass
class HumanInloopRemoteRecordConfig(RecordConfig):
    pretrained_name_or_path: str = ""
    policy_type: str = "evo1"
    server_address: str = "127.0.0.1:8080"
    actions_per_chunk: int = 50
    policy_device: str = "cuda"

    def __post_init__(self):
        super().__post_init__()
        if self.policy is not None or self.async_policy_inference or self.acp_inference.enable:
            raise ValueError("Choose the remote backend without a local policy or ACP.")
        if self.policy_type != "evo1" or self.robot.type != "bi_so_follower":
            raise ValueError("Remote HIL requires Evo-1 and bi_so_follower.")
        if self.teleop is None or self.teleop.type != "bi_so_leader":
            raise ValueError("Remote HIL requires bi_so_leader.")
        if not self.pretrained_name_or_path or not self.server_address:
            raise ValueError("Set the server address and checkpoint path on the server.")
        if not 1 <= self.async_inference.blend_steps <= self.async_inference.refill_steps < self.actions_per_chunk:
            raise ValueError("Require 1 <= blend_steps <= refill_steps < actions_per_chunk.")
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
        cfg.collector_policy_id_policy = f"remote/evo1/{name}"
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
