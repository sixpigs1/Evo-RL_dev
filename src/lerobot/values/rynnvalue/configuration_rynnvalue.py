"""Configuration for the optional RynnValue backend."""

from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.value_reward import ValueRewardConfig
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig


@PreTrainedConfig.register_subclass("rynnvalue")
@dataclass
class RynnValueConfig(PreTrainedConfig):
    model_id: str = "Alibaba-DAMO-Academy/RynnValue-8B"
    revision: str | None = None
    trust_remote_code: bool = False
    task_index_feature: str = "task_index"
    camera: str | None = None
    instruction: str | None = None
    robot_description: str = "a robot"
    camera_description: str = "a camera"
    history_frames: int = 8
    image_width: int = 320
    image_height: int = 240
    cache_frames: int = 64
    sampling: str = "episode"
    prefixes_per_episode: int = 128
    val_episodes: list[int] | None = None
    val_fraction: float = 0.1
    val_every: int | None = None
    val_progress: float = 0.05
    mode: str = "lora"
    dtype: str = "bfloat16"
    lora_rank: int = 16
    lora_alpha: float = 32
    lora_dropout: float = 0.05
    lora_lr: float = 1e-5
    head_lr: float = 5e-5
    relative_weight: float = 0.25
    gradient_checkpointing: bool = True
    accumulation_steps: int = 1
    warmup_steps: int | None = None
    check_finite: bool = True
    reward: ValueRewardConfig | None = None
    push_to_hub: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.reward is not None:
            self.reward.validate()
        if self.mode not in ("head", "lora") or self.dtype not in ("bfloat16", "float32"):
            raise ValueError("Expected head/lora and bfloat16/float32")
        if (
            self.sampling not in ("episode", "frame")
            or min(
                self.prefixes_per_episode,
                self.accumulation_steps,
                self.lora_rank,
                self.image_width,
                self.image_height,
            )
            < 1
        ):
            raise ValueError("Invalid sampling, dimensions, accumulation or LoRA rank")
        if (
            self.history_frames < 2
            or self.cache_frames < 0
            or not 0 <= self.val_fraction < 1
            or not 0 < self.val_progress <= 1
        ):
            raise ValueError("Invalid history, cache or validation settings")
        if (
            not 0 <= self.lora_dropout < 1
            or min(self.head_lr, self.lora_lr, self.lora_alpha) <= 0
            or self.relative_weight < 0
        ):
            raise ValueError("Invalid optimizer or loss settings")
        if min(self.val_every or 0, self.warmup_steps or 0) < 0:
            raise ValueError("Intervals must be nonnegative")

    def validate_features(self):
        pass

    def get_optimizer_preset(self):
        return AdamWConfig(lr=self.head_lr, weight_decay=0.01, grad_clip_norm=1.0)

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.head_lr,
            decay_lr=self.head_lr / 10,
            num_warmup_steps=self.warmup_steps or 0,
            num_decay_steps=1,
        )

    @property
    def observation_delta_indices(self):
        return None

    action_delta_indices = observation_delta_indices
    reward_delta_indices = observation_delta_indices
