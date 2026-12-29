# RynnValue for Evo-RL

The optional [RynnValue](https://github.com/alibaba-damo-academy/RynnValue) backend
uses one camera and a sequence of observations. PiStar06 remains the default.
Use a separate environment from policies that require a patched Transformers build.

```bash
python -m pip install -e '.[rynnvalue]'
```

Use CUDA PyTorch and a BF16-capable GPU, or select `--value.dtype=float32`.
The model and processor use Hugging Face custom Python code. Review the code before
opting in, and pin a reviewed commit with `--value.revision=COMMIT_SHA` or supply a
trusted local model directory. Only load training configs and checkpoints you trust.
The examples use a placeholder dataset ID and camera key.

## Train

```bash
lerobot-value-train \
  --dataset.repo_id=org/dataset \
  --value.type=rynnvalue \
  --value.model_id=Alibaba-DAMO-Academy/RynnValue-8B \
  --value.trust_remote_code=true \
  --value.device=cuda \
  --value.camera=observation.images.front \
  --value.mode=lora \
  --value.history_frames=8 \
  --value.dtype=bfloat16 \
  --value.accumulation_steps=4 \
  --value.val_fraction=0.1 \
  --value.val_progress=0.05 \
  --reward.mode=time_takeover \
  --reward.takeover_cost=150 \
  --batch_size=1 --num_workers=2 --steps=1000 \
  --log_freq=10 --save_freq=250 \
  --output_dir=outputs/value_train/rynn
```

- Use a non-streaming LeRobot v3 dataset with complete episodes. Set
  `--dataset.root` for local data. The camera is inferred for a single stream.
  Task text comes from each frame's task index. Optional overrides are
  `--value.instruction`, `--value.robot_description` and `--value.camera_description`.
  Each example samples uniformly from the episode start through the current frame,
  repeating early frames as needed. Images default to 320 × 240. The per-worker
  decoded image cache is bounded by `--value.cache_frames`.
- Each episode needs an explicit `episode_success` label (success/failure or
  binary). Configure `--targets.success_field` for training and
  `--dataset.success_field` for inference. Only successes enter training and
  validation. Use `--value.val_episodes='[2,9]'` for an explicit held-out list.
  Otherwise a seeded fraction is held out, leaving at least one training episode.
  Each pass samples up to 128 distinct prefixes per episode. Select
  `--value.sampling=frame` for all frames. Steps count optimizer updates.
- Each transition costs one frame. A switch from autonomous control to intervention
  adds the takeover cost on the preceding transition. Initial and terminal flags
  do not trigger a penalty. The default binary column is
  `complementary_info.is_intervention` (`--reward.intervention_field`).
  Use `--reward.mode=time` if it is absent. Remaining cost is divided by dataset FPS.
  Relative labels measure elapsed seconds between successive sampled frames.
- Use `--value.mode=head` to train only the absolute and relative heads.
  LoRA additionally adapts language attention and MLP projections with rank 16,
  alpha 32 and dropout 0.05. Vision stays frozen. Head and adapter peak rates
  default to 5e-5 and 1e-5. The preset uses AdamW, 5% warmup and cosine decay.
  Language gradient checkpointing is enabled for LoRA.
- Validation uses up to eight fixed prefixes per held-out episode every 5% of
  updates, independent of saving. Override with `--value.val_every=100`.
  The objective is absolute loss plus `--value.relative_weight` (default 0.25)
  times relative loss. MAE and RMSE measure the final slot in seconds.
  Non-finite losses or gradient norms halt training before the update.
- For 4B use `--value.model_id=Alibaba-DAMO-Academy/RynnValue-4B`.
  For DDP replace the executable with
  `accelerate launch --multi_gpu --num_processes=2 --mixed_precision=no $(which lerobot-value-train)`.
  Model dtype is controlled separately. Global batch equals per-rank batch times
  process count times accumulation steps. Each GPU must fit the full base.

Checkpoints contain trainable tensors and configuration. The frozen model and
processor must remain available. Resume with the same dataset, world size and
batch settings, using the same launch prefix as training.

```bash
lerobot-value-train \
  --config_path=outputs/value_train/rynn/checkpoints/last/pretrained_model/value_train_config.json \
  --resume=true
```

## Label a dataset

```bash
lerobot-value-infer \
  --dataset.repo_id=org/dataset \
  --dataset_copy_dir=outputs/annotated \
  --inference.checkpoint_path=outputs/value_train/rynn \
  --inference.trust_remote_code=true \
  --runtime.device=cuda --runtime.batch_size=2 --runtime.num_workers=2 \
  --acp.enable=true --acp.n_step=50 --acp.smoothing_window=15 \
  --acp.threshold_scope=global --acp.positive_ratio=0.70 \
  --acp.force_intervention_positive=true --acp.include_forced_in_ratio=true
```

The command resolves the latest Evo-RL checkpoint and inherits its reward settings.
The copy destination must be new and outside the source. Omitting it **edits the
source in place**. Include only the episodes intended for the quota. Subset
annotation leaves other rows unchanged or fills new columns with NaN/zero.
Use `--viz.enable=true --viz.episodes=0` for an overlay.

The stored value is the predicted remaining cost, optionally averaged within each
episode using an odd centered window and repeated edges. This smoothing is offline.
Advantage is current cost minus accumulated transition costs minus future cost.
Successful endpoints bootstrap from zero. Failed endpoints retain their prediction.
Higher advantage is better. Terminal frames have zero advantage and are excluded
from ranking. Forced intervention frames always receive a positive indicator.

The example ranks all valid transitions together, counting interventions toward
the rounded quota. Ties preserve dataset order. If interventions alone exceed
the quota, they remain positive and a warning is emitted. Demonstrations have
no special quota. Defaults use per-task ranking, a ratio of 0.3 among unforced
transitions and no smoothing. The standard `complementary_info.value`,
`complementary_info.advantage` and `complementary_info.acp_indicator` fields feed
the existing ACP workflow.
