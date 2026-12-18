<h1 align="center">Evo-RL</h1>

<p align="center">
  <a href="https://MINT-SJTU.github.io/Evo-RL/"><img alt="project website" src="https://img.shields.io/badge/Project-Website-0ea5e9"/></a>
  <a href="https://github.com/huggingface/lerobot"><img alt="lerobot version" src="https://img.shields.io/badge/LeRobot-0.4.4-f59e0b"/></a>
  <a href="https://evorl.example.com/wechat-post"><img alt="wechat post" src="https://img.shields.io/badge/WeChat-Official%20Post-07c160"/></a>
  <a href="#community-channels"><img alt="wechat group join us" src="https://img.shields.io/badge/WeChat%20Group-Join%20Us-a855f7?logo=wechat&logoColor=white"/></a>
  <a href="https://arxiv.org/abs/2610.13345"><img alt="Evo-RL paper on arXiv" src="https://img.shields.io/badge/Paper-arXiv%3A2610.13345-b31b1b"/></a>
  <a href="https://huggingface.co/datasets/MINT-SJTU/RW-RL-Dataset"><img alt="RW-RL dataset on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-RW--RL-ffcc4d"/></a>
  <a href="./LICENSE"><img alt="license" src="https://img.shields.io/badge/License-Apache--2.0-ef4444"/></a>
</p>

<p align="center"><strong>MINT@SJTU</strong></p>

<p align="center"><strong>Architecture Overview</strong></p>

<p align="center">
  <img alt="Evo-RL Pipeline Overview" src="./website/assets/images/overview.png" width="96%"/>
</p>

## 🎯 Evo-RL Focus

- **Open real-world RL on two platforms**: we build and release full real-world RL pipelines on SO101 and AgileX (PiPER/PiPER-X).
- **Open code, models, and datasets for reproducibility**: we continuously release runnable offline RL assets so more people can reproduce results and apply them to real-world tasks.
- **Open algorithm and community co-evolution**: we reproduce existing real-world RL methods, propose new methods, and keep publishing data/benchmarks to grow a collaborative open-source community.

## 🚀 News

- **[2026-06-30]** Added a detailed Hugging Face dataset card for the RW-RL Dataset, including visual examples, release statistics, file layout, modalities, and download instructions.
- **[2026-03-07]** Added AgileX (PiPER/PiPER-X) support for real-world RL.
- **[2026-02-26]** First SO101 real-world RL baseline and reproducible CLI workflow are released.

## 🧭 Table of Contents

| Getting Started                        | Training Pipeline                                                            | Project Info                                |
| -------------------------------------- | ---------------------------------------------------------------------------- | ------------------------------------------- |
| [⚡ Quick Start](#quick-start)         | [4) Value Function Training](#value-function-training)                       | [Model & Dataset](#model--dataset)          |
| [1) Installation](#installation)       | [5) Value Inference](#value-inference)                                       | [Community Channels](#community-channels)   |
| [2) Hardware Setup](#hardware-setup)   | [6) Policy Training](#policy-training)                                       | [Affiliations](#affiliations)               |
| [3) Data Collection](#data-collection) | [7) Closed-loop Rollout and Next Round](#closed-loop-rollout-and-next-round) | [Citation](#citation) / [License](#license) |

<p align="center"><strong>Value Visual Results</strong></p>

<p align="center"><small><strong>Success Case</strong></small></p>

<p align="center">
  <img alt="Value Overlay Success Episode 0405" src="./website/assets/gifs/value_success.gif" width="96%"/>
</p>

<p align="center"><small><strong>Failure Case</strong></small></p>

<p align="center">
  <img alt="Value Overlay Failure Episode 0697" src="./website/assets/gifs/value_failure.gif" width="96%"/>
</p>

<p align="center"><strong>Policy Rollout Visual Results</strong></p>

<p align="center">
  <img alt="Policy Rollout Result 1" src="./website/assets/gifs/policy_rollout_1.gif" width="48%"/>
  <img alt="Policy Rollout Result 2" src="./website/assets/gifs/policy_rollout_2.gif" width="48%"/>
</p>

<p align="center"><strong>Human-in-the-Loop Visual Results</strong></p>

<p align="center">
  <img alt="Human-in-the-Loop Result 1" src="./website/assets/gifs/hitl_1.gif" width="48%"/>
  <img alt="Human-in-the-Loop Result 2" src="./website/assets/gifs/hitl_2.gif" width="48%"/>
</p>

<a id="quick-start"></a>

## ⚡ Quick Start

**LeRobot-aligned foundation:** we use LeRobot as the base of this codebase because its inference and data-collection logic are highly aligned with real-world RL workflows.

<a id="installation"></a>

### 1) Installation

```bash
git clone https://github.com/MINT-SJTU/Evo-RL.git
cd Evo-RL
conda create -y -n evo-rl python=3.10
conda activate evo-rl
pip install -e .
```

For setup details and platform-specific dependencies, follow the official [LeRobot configuration guide](https://huggingface.co/docs/lerobot/installation).

<a id="hardware-setup"></a>

### 2) Hardware Setup

#### SO Series (SO100/SO101)

For SO-series calibration and teleoperation, install the hardware extra in the `evo-rl` environment:

```bash
python -m pip install -e '.[so-series]'
```

This includes the Feetech SDK (imported as `scservo_sdk`) and Transformers, which the current CLI imports during startup. For Pi0/Pi0.5 and RL Token, install `requirements-openpi.txt` as shown in the RLT setup below. It uses the project's pinned OpenPI Transformers build.

For SO-series setup, please follow the [official tutorial](https://wiki.seeedstudio.com/cn/lerobot_so100m/) in detail and complete all installation and configuration steps there before continuing.
The examples below use **SO101** as the reference configuration.

#### Device path recommendation

Recommended path strategy:

- **Robot serial:** use `/dev/serial/by-id/` (stable across reboots).
- **Cameras:** prefer `/dev/v4l/by-id/`; if IDs are not unique, use `/dev/v4l/by-path/`.
- In examples below: robot ports use `by-id`, camera paths use `by-path`.

You can inspect available stable paths with:

```bash
ls -l /dev/serial/by-id/
ls -l /dev/v4l/by-id/
ls -l /dev/v4l/by-path/
```

For single-arm users, no major changes are required. After setup, run the command below to verify your system is ready for the next stage:

```bash
lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port=/dev/serial/by-id/<SO101_FOLLOWER_PORT> \
  --robot.id=my_so101_follower \
  --teleop.type=so101_leader \
  --teleop.port=/dev/serial/by-id/<SO101_LEADER_PORT> \
  --teleop.id=my_so101_leader
```

For dual-arm users, we recommend mirroring the mechanical parts corresponding to servos 4/5/6 on the left leader and left follower arms, which usually provides a more natural bimanual operation feel.

Before running the dual-arm command, make sure calibration files exist under `~/.cache/huggingface/lerobot/calibration/` like:

```text
calibration/
├── robots
│   └── so_follower
│       ├── bi_so101_follower_left.json
│       └── bi_so101_follower_right.json
└── teleoperators
    └── so_leader
        ├── bi_so101_leader_left.json
        └── bi_so101_leader_right.json
```

This layout is slightly different from single-arm setup.

Then run this command to verify dual-arm setup:

```bash
lerobot-teleoperate \
  --robot.type=bi_so_follower \
  --robot.left_arm_config.port=/dev/serial/by-id/<LEFT_FOLLOWER_PORT> \
  --robot.right_arm_config.port=/dev/serial/by-id/<RIGHT_FOLLOWER_PORT> \
  --robot.id=bi_so101_follower \
  --teleop.type=bi_so_leader \
  --teleop.left_arm_config.port=/dev/serial/by-id/<LEFT_LEADER_PORT> \
  --teleop.right_arm_config.port=/dev/serial/by-id/<RIGHT_LEADER_PORT> \
  --teleop.id=bi_so101_leader
```

#### Camera configuration

Before data collection, validate camera mapping first.

Check whether each camera supports your target setting (for example, `640x480 @ 30`):

```bash
v4l2-ctl -d /dev/v4l/by-path/<CAM_PATH> --list-formats-ext
```

Single-arm camera check (example):

```bash
lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port=/dev/serial/by-id/<SO101_FOLLOWER_PORT> \
  --robot.id=my_so101_follower \
  --robot.cameras='{ front: {type: opencv, index_or_path: "/dev/v4l/by-path/<FRONT_CAM>", width: 640, height: 480, fps: 30}}' \
  --teleop.type=so101_leader \
  --teleop.port=/dev/serial/by-id/<SO101_LEADER_PORT> \
  --teleop.id=my_so101_leader \
  --display_data=true
```

Dual-arm camera check (example):

```bash
lerobot-teleoperate \
  --robot.type=bi_so_follower \
  --robot.left_arm_config.port=/dev/serial/by-id/<LEFT_FOLLOWER_PORT> \
  --robot.right_arm_config.port=/dev/serial/by-id/<RIGHT_FOLLOWER_PORT> \
  --robot.id=my_bi_so101_follower \
  --robot.left_arm_config.cameras='{ wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<LEFT_WRIST_CAM_PATH>", width: 640, height: 480, fps: 30}}' \
  --robot.right_arm_config.cameras='{ wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<RIGHT_WRIST_CAM_PATH>", width: 640, height: 480, fps: 30}, front: {type: opencv, index_or_path: "/dev/v4l/by-path/<FRONT_CAM_PATH>", width: 640, height: 480, fps: 30}}' \
  --teleop.type=bi_so_leader \
  --teleop.left_arm_config.port=/dev/serial/by-id/<LEFT_LEADER_PORT> \
  --teleop.right_arm_config.port=/dev/serial/by-id/<RIGHT_LEADER_PORT> \
  --teleop.id=my_bi_so101_leader \
  --display_data=true
```

For dual-arm camera mapping, it is fine to attach `front` under either the left-arm or right-arm camera config. If you use more camera views, place them under either the left or right arm camera config as well.

If needed, you can also use temporary device paths (for example `/dev/ttyACM*` and `/dev/video*`) during initial debugging.

<a id="agilex-piper-setup"></a>

#### AgileX (PiPER/PiPER-X)

PiPER commands use the USB-CAN adapter's stable `ID_SERIAL_SHORT` instead of a temporary Linux
`canN` name. List the connected adapters with:

```bash
for device in /sys/class/net/*; do
  [ "$(cat "$device/type" 2>/dev/null)" = "280" ] || continue
  serial=$(udevadm info --query=property --path="$device" | sed -n 's/^ID_SERIAL_SHORT=//p')
  echo "$(basename "$device"): $serial"
done
```

Then configure the adapters needed for the run:

```bash
lerobot-setup-can --mode=setup \
  --usb_can_serials=<USB_CAN_SERIAL_1>,<USB_CAN_SERIAL_2>,<USB_CAN_SERIAL_3>,<USB_CAN_SERIAL_4>
```

For single-arm users, run the command below to verify the system is ready:

```bash
lerobot-teleoperate \
  --robot.type=piperx_follower \
  --robot.port=<FOLLOWER_USB_CAN_SERIAL> \
  --robot.id=my_piperx_follower \
  --teleop.type=piperx_leader \
  --teleop.port=<LEADER_USB_CAN_SERIAL> \
  --teleop.id=my_piperx_leader
```

For bimanual users, run this command to verify dual-arm teleoperation:

```bash
lerobot-teleoperate \
  --robot.type=bi_piperx_follower \
  --robot.id=my_bi_piperx_follower \
  --robot.left_arm_config.port=<LEFT_FOLLOWER_USB_CAN_SERIAL> \
  --robot.right_arm_config.port=<RIGHT_FOLLOWER_USB_CAN_SERIAL> \
  --teleop.type=bi_piperx_leader \
  --teleop.id=my_bi_piperx_leader \
  --teleop.left_arm_config.port=<LEFT_LEADER_USB_CAN_SERIAL> \
  --teleop.right_arm_config.port=<RIGHT_LEADER_USB_CAN_SERIAL>
```

For PiPER (non-X), replace `bi_piperx_follower`/`bi_piperx_leader` with `bi_piper_follower`/`bi_piper_leader`.

<a id="data-collection"></a>

### 3) Data Collection

Collect rollout data with `lerobot-human-inloop-record`.

#### SO Series (SO100/SO101)

Bimanual template:

```bash
lerobot-human-inloop-record \
  --robot.type=bi_so_follower \
  --robot.left_arm_config.port=/dev/serial/by-id/<LEFT_FOLLOWER_PORT> \
  --robot.right_arm_config.port=/dev/serial/by-id/<RIGHT_FOLLOWER_PORT> \
  --robot.id=my_bi_so101_follower \
  --robot.left_arm_config.cameras='{ wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<LEFT_WRIST_CAM_PATH>", width: 640, height: 480, fps: 30, fourcc: "MJPG"}}' \
  --robot.right_arm_config.cameras='{ wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<RIGHT_WRIST_CAM_PATH>", width: 640, height: 480, fps: 30, fourcc: "MJPG"}, front: {type: intelrealsense, serial_number_or_name: "<REALSENSE_SN>", width: 640, height: 480, fps: 30, warmup_s: 2}}' \
  --teleop.type=bi_so_leader \
  --teleop.left_arm_config.port=/dev/serial/by-id/<LEFT_LEADER_PORT> \
  --teleop.right_arm_config.port=/dev/serial/by-id/<RIGHT_LEADER_PORT> \
  --teleop.id=my_bi_so101_leader \
  --dataset.repo_id=<HF_USERNAME_OR_ORG>/<DATASET_NAME> \
  --dataset.single_task="<YOUR_TASK_DESCRIPTION>" \
  --dataset.num_episodes=<NUM_EPISODES> \
  --dataset.episode_time_s=<EPISODE_SECONDS> \
  --dataset.reset_time_s=<RESET_SECONDS> \
  --dataset.push_to_hub=true \
  --display_data=true
```

Recommendation: use **`fourcc: "MJPG"`** for OpenCV and **`warmup_s`** for RealSense. In this example `front` uses RealSense, but you can switch it to OpenCV with the same structure.

#### AgileX (PiPER/PiPER-X)

Bimanual template (left/right, PiPER-X example):

```bash
lerobot-human-inloop-record \
  --robot.type=bi_piperx_follower \
  --robot.id=my_bi_piperx_follower \
  --robot.left_arm_config.port=<LEFT_FOLLOWER_USB_CAN_SERIAL> \
  --robot.right_arm_config.port=<RIGHT_FOLLOWER_USB_CAN_SERIAL> \
  --teleop.type=bi_piperx_leader \
  --teleop.id=my_bi_piperx_leader \
  --teleop.left_arm_config.port=<LEFT_LEADER_USB_CAN_SERIAL> \
  --teleop.right_arm_config.port=<RIGHT_LEADER_USB_CAN_SERIAL> \
  --dataset.repo_id=<HF_USERNAME_OR_ORG>/<DATASET_NAME> \
  --dataset.single_task="<YOUR_TASK_DESCRIPTION>" \
  --dataset.num_episodes=<NUM_EPISODES> \
  --dataset.episode_time_s=<EPISODE_SECONDS> \
  --dataset.reset_time_s=<RESET_SECONDS> \
  --dataset.push_to_hub=true \
  --display_data=true
```

Hotkeys:

- `i`: toggle intervention mode (policy <-> teleop takeover)
- `s`: mark success and end current episode
- `f`: mark failure and end current episode
- `Right Arrow`: end the current loop early
- `Left Arrow`: end early and re-record the current episode
- `Esc`: stop the recording session

Quick quality check:

```bash
lerobot-dataset-report --dataset <HF_USERNAME_OR_ORG>/<DATASET_NAME>
```

This prints: dataset meta, totals, episode-length stats/histogram, success/intervention metrics, task list, and full feature schema.

<a id="value-function-training"></a>

### 4) Value Function Training

Train the value function on the current dataset. Current default: [Pi\*0.6](https://www.pi.website/blog/pistar06) (`--value.type=pistar06`).

Single-GPU template:

```bash
lerobot-value-train \
  --dataset.repo_id=<HF_USERNAME_OR_ORG>/<DATASET_NAME> \
  --value.type=pistar06 \
  --value.dtype=bfloat16 \
  --value.push_to_hub=true \
  --value.repo_id=<HF_USERNAME_OR_ORG>/<VALUE_MODEL_REPO> \
  --batch_size=64 \
  --output_dir=outputs/value_train/<RUN_NAME> \
  --job_name=<RUN_NAME> \
  --wandb.enable=true
```

Multi-GPU template:

```bash
accelerate launch --gpu_ids="<GPU_ID_LIST>" \
  --multi_gpu \
  --num_processes="<NUM_GPUS>" \
  --mixed_precision=bf16 \
  --module lerobot.scripts.lerobot_value_train \
  --batch_size="<PER_GPU_BATCH_SIZE>" \
  "<VALUE_TRAIN_ARGS>"
```

To plug in a different value function, minimal path in this repo:

- Add `src/lerobot/values/<your_value>/configuration_<your_value>.py` with `@PreTrainedConfig.register_subclass("<your_value>")`.
- Add `src/lerobot/values/<your_value>/modeling_<your_value>.py` with `<YourValue>Policy(PreTrainedPolicy)` (implement at least `forward`, `predict_value`, and `build_training_raw_batch_hook` for `lerobot-value-train`).
- Add `src/lerobot/values/<your_value>/processor_<your_value>.py` with `make_<your_value>_pre_post_processors(...)`.
- Remove/replace the current `pistar06`-only type checks in `src/lerobot/configs/value_train.py` and `src/lerobot/scripts/lerobot_value_infer.py`.

<a id="value-inference"></a>

### 5) Value Inference

Infer value signals and write value/advantage/indicator back to the dataset:

- `value`: estimated return-to-go of the current frame.
- `advantage`: relative improvement signal (higher means better-than-baseline trajectory quality).
- `indicator`: binarized training tag derived from advantage.

Single-GPU template:

```bash
lerobot-value-infer \
  --dataset.repo_id=<HF_USERNAME_OR_ORG>/<DATASET_NAME> \
  --inference.checkpoint_path=outputs/value_train/<RUN_NAME> \
  --runtime.device=cuda \
  --runtime.batch_size=64 \
  --acp.enable=true \
  --acp.n_step=50 \
  --acp.positive_ratio=0.3 \
  --acp.value_field=complementary_info.value_<TAG> \
  --acp.advantage_field=complementary_info.advantage_<TAG> \
  --acp.indicator_field=complementary_info.acp_indicator_<TAG> \
  --output_dir=outputs/value_infer/<RUN_NAME> \
  --job_name=<RUN_NAME>.infer
```

Multi-GPU template:

```bash
accelerate launch --gpu_ids="<GPU_ID_LIST>" \
  --multi_gpu \
  --num_processes="<NUM_GPUS>" \
  --mixed_precision=bf16 \
  --module lerobot.scripts.lerobot_value_infer \
  "<VALUE_INFER_ARGS>"
```

Parameter notes:

```bash
--acp.n_step: n-step advantage horizon.
--acp.positive_ratio: positive label ratio after advantage binarization (e.g., 0.3 = top 30% per task).
```

Expected new columns:

```bash
complementary_info.value_<TAG>
complementary_info.advantage_<TAG>
complementary_info.acp_indicator_<TAG>
```

These columns are written back to the original dataset specified by `--dataset.repo_id`.

<a id="policy-training"></a>

### 6) Policy Training

Train the policy with advantage-conditioned tags.
**Policy requirement:** it must support **text/task input**, because Advantage-Conditioned tags are injected into **task text**.

Single-GPU template:

```bash
lerobot-train \
  --dataset.repo_id=<HF_USERNAME_OR_ORG>/<DATASET_NAME> \
  --policy.type=<POLICY_TYPE> \
  --policy.pretrained_path=<POLICY_PRETRAINED_PATH> \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --batch_size=32 \
  --steps=30000 \
  --acp.enable=true \
  --acp.indicator_field=complementary_info.acp_indicator_<TAG> \
  --acp.indicator_dropout_prob=0.3 \
  --output_dir=outputs/train/<RUN_NAME> \
  --job_name=<RUN_NAME> \
  --wandb.enable=true \
  --policy.push_to_hub=true \
  --policy.repo_id=<HF_USERNAME_OR_ORG>/<POLICY_REPO>
```

`--acp.indicator_dropout_prob` controls tag drop rate in task text; `0.3` helps learn both tagged and untagged conditions.

Important checks:

- `--acp.indicator_field` must exist in the dataset and be **binary (`0/1`)**.

Multi-GPU template:

```bash
accelerate launch --gpu_ids="<GPU_ID_LIST>" \
  --multi_gpu \
  --num_processes="<NUM_GPUS>" \
  --mixed_precision=bf16 \
  --module lerobot.scripts.lerobot_train \
  --batch_size="<PER_GPU_BATCH_SIZE>" \
  "<POLICY_TRAIN_ARGS>"
```

<a id="closed-loop-rollout-and-next-round"></a>

### 7) Closed-loop Rollout and Next Round

Deploy the trained policy in human-in-loop mode and collect the next dataset round:

```bash
lerobot-human-inloop-record \
  --robot.type=bi_so_follower \
  --robot.left_arm_config.port=/dev/serial/by-id/<LEFT_FOLLOWER_PORT> \
  --robot.right_arm_config.port=/dev/serial/by-id/<RIGHT_FOLLOWER_PORT> \
  --robot.id=my_bi_so101_follower \
  --robot.left_arm_config.cameras='{ wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<LEFT_WRIST_CAM_PATH>", width: 640, height: 480, fps: 30, fourcc: "MJPG"}}' \
  --robot.right_arm_config.cameras='{ wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<RIGHT_WRIST_CAM_PATH>", width: 640, height: 480, fps: 30, fourcc: "MJPG"}, front: {type: intelrealsense, serial_number_or_name: "<REALSENSE_SN>", width: 640, height: 480, fps: 30, warmup_s: 2}}' \
  --teleop.type=bi_so_leader \
  --teleop.left_arm_config.port=/dev/serial/by-id/<LEFT_LEADER_PORT> \
  --teleop.right_arm_config.port=/dev/serial/by-id/<RIGHT_LEADER_PORT> \
  --teleop.id=my_bi_so101_leader \
  --dataset.repo_id=<HF_USERNAME_OR_ORG>/<DATASET_NAME_NEXT_ROUND> \
  --dataset.single_task="<YOUR_TASK_DESCRIPTION>" \
  --dataset.num_episodes=<NUM_EPISODES> \
  --dataset.episode_time_s=<EPISODE_SECONDS> \
  --dataset.reset_time_s=<RESET_SECONDS> \
  --dataset.push_to_hub=true \
  --display_data=true \
  --policy.path=<POLICY_CHECKPOINT_OR_HUB_ID> \
  --resume=true
```

Dataset continuation options:

- **Append in place:** keep `--resume=true` and continue recording into the same dataset.
- **Merge multiple rounds:** use the official dataset editor to merge separate datasets.

```bash
lerobot-edit-dataset \
  --repo_id=<HF_USERNAME_OR_ORG>/<MERGED_DATASET_NAME> \
  --operation.type=merge \
  --operation.repo_ids="['<HF_USERNAME_OR_ORG>/<DATASET_ROUND_1>','<HF_USERNAME_OR_ORG>/<DATASET_ROUND_2>']"
```

Additional data attributes vs default `lerobot-record` behavior:

- `complementary_info.policy_action`: policy output action at each step.
- `complementary_info.is_intervention`: whether current step is in intervention.
- `complementary_info.state`: intervention state-machine state.
- `complementary_info.collector_policy_id`: step-level action source ID (`human` or policy ID).
- Episode metadata `episode_success`: success/failure label saved per episode.

Iterative training loop (abstract):

```text
[Multi-task demonstration data pool]
        |
        v
[Offline RL pretraining for a vision-language-action policy]
        |
        v
[Task-specific initialization / fine-tuning from demonstrations]
        |
        v
|---- Iteration k = 1..K -------------------------------------|
| 1) Deploy current policy π_k and collect new rollout data   |
| 2) Merge into data pool: D <- D U new_data                  |
| 3) Train value function on D                                |
| 4) Infer advantage and binarize into indicator tags         |
| 5) Train advantage-conditioned policy to get π_{k+1}        |
|-------------------------------------------------------------|
        |
        v
[Stronger policy with improved success rate and throughput]
```

## Model & Dataset

- Hugging Face dataset: [MINT-SJTU/RW-RL-Dataset](https://huggingface.co/datasets/MINT-SJTU/RW-RL-Dataset)

**RW-RL Dataset** is the companion real-world reinforcement learning dataset for Evo-RL. It is organized around iterative policy improvement on real robots, including teleoperation demonstrations, human-in-the-loop intervention data, policy rollout traces, episode-level success/failure labels, intervention states, and complementary signals used for value/reward modeling.

The dataset is designed to support offline RL, value learning, advantage-conditioned policy training, and closed-loop rollout analysis across real robot tasks. Please refer to the Hugging Face dataset card for release notes, schema details, splits, and version tags.

## Community Channels

- WeChat official post: [Coming Soon](https://evorl.example.com/wechat-post)
- Documentation: [`docs/README.md`](./docs/README.md)
- GitHub Issues: [Create an issue](https://github.com/MINT-SJTU/Evo-RL/issues)
- Email: business@evomind-tech.com
- Get into WeChat group by scanning QR code:

 <!-- 
<p align="center">
  <img alt="EvoMind WeChat QR" src="./website/assets/images/rlgroup.jpg" width="220"/>
  <!-- <img alt="EvoMind WeChat QR" src="./website/assets/images/WZJHOfficial.png" width="220"/> -->
</p>
 -->

- Get into WeChat Group or get So101 Supplier, please contact the following  WeChat, 加群（注明加真机强化学习群）/So101 设备提供商:
<p align="center">
  <img alt="So101 Supplier" src="./website/assets/images/so101provider.jpg" width="220"/>
</p>

## Affiliations

<p align="center">
  <img alt="SJTU community visual" src="./website/assets/images/sjtu.png" height="68"/>
  <img alt="EvoMind" src="./website/assets/images/evomind1.png" height="60"/>
</p>

## Citation

```bibtex
@misc{ye2026evorl,
  title         = {Evo-RL: Iterative Robot Reinforcement Learning from Selective Experience},
  author        = {Kai Ye and Yifan Jin and Qianhang Luo and Hongru Zhang and Jiedong Zhang and Shuyuan Hu and Song-Yuan Wu and Jihai Xu and Jie Zhao and Bo Zhao},
  year          = {2026},
  eprint        = {2610.13345},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2610.13345}
}
```

## License

Apache-2.0. See [LICENSE](./LICENSE).

## Star History

[![Star History Chart](https://api.star-history.com/image?repos=MINT-SJTU/Evo-RL&type=date&legend=top-left)](https://www.star-history.com/?repos=MINT-SJTU%2FEvo-RL&type=date&legend=top-left)

## Pi0.5 RL Token on dual SO-101

The RLT code was ported from [MINT-SJTU/Evo-RLT at ab8a6dd](https://github.com/MINT-SJTU/Evo-RLT/tree/ab8a6dd).

This workflow uses a CUDA workstation and two SO-101 leader/follower pairs. Run the hardware steps with the operator next to the robot and a clear work area. Use the same task text, camera layout, joint order, units, and FPS used for the SFT checkpoint and dataset.

### 1. Install and identify hardware

In the CUDA-enabled Pi0.5 environment, install the OpenPI requirements from the repository root.

```bash
python -m pip install -r requirements-openpi.txt
lerobot-info
lerobot-find-port
lerobot-find-cameras
```

`requirements-openpi.txt` installs the Pi0/Pi0.5 dependency profile, including
the OpenPI Transformers revision, the Feetech SDK and SentencePiece. Use this
profile in a dedicated environment. The Ubuntu and macOS general requirements,
`.[all]` and `.[so-series]` use regular Transformers and should be installed in
a separate environment from the OpenPI profile.

Verify that the active Python sees the replacement modules before loading a policy.

```bash
python -c 'import transformers; from transformers.models.siglip import check; assert check.check_whether_transformers_replace_is_installed_correctly(); print(transformers.__version__, transformers.__file__)'
```

Replace the quoted angle-bracket placeholders in each command with your device
paths or model values. Use the same bimanual IDs for teleoperation, recording
and deployment. For the example IDs, the follower calibration files are
`rlt_follower_left.json` and `rlt_follower_right.json` under `robots/so_follower`.
The leader files are `rlt_leader_left.json` and `rlt_leader_right.json` under
`teleoperators/so_leader`. Follow the SO-series calibration layout
above or use the IDs of your existing calibrated pair. Use `use_degrees=false`
on all arms if the checkpoint and dataset use normalized joint units.

```bash
lerobot-teleoperate \
  --robot.type=bi_so_follower \
  --robot.id=rlt_follower \
  --robot.left_arm_config.port="/dev/serial/by-id/<LEFT_FOLLOWER>" \
  --robot.right_arm_config.port="/dev/serial/by-id/<RIGHT_FOLLOWER>" \
  --robot.left_arm_config.use_degrees=true \
  --robot.right_arm_config.use_degrees=true \
  --robot.left_arm_config.cameras='{wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<LEFT_WRIST>", width: 640, height: 480, fps: 30, fourcc: MJPG}}' \
  --robot.right_arm_config.cameras='{wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<RIGHT_WRIST>", width: 640, height: 480, fps: 30, fourcc: MJPG}, front: {type: opencv, index_or_path: "/dev/v4l/by-path/<FRONT>", width: 640, height: 480, fps: 30, fourcc: MJPG}}' \
  --teleop.type=bi_so_leader \
  --teleop.id=rlt_leader \
  --teleop.left_arm_config.port="/dev/serial/by-id/<LEFT_LEADER>" \
  --teleop.right_arm_config.port="/dev/serial/by-id/<RIGHT_LEADER>" \
  --teleop.left_arm_config.use_degrees=true \
  --teleop.right_arm_config.use_degrees=true \
  --display_data=true
```

Check both wrists and the front camera, joint directions and grippers. Stop
teleoperation before starting a recording or deployment. The example uses
`observation.images.left_wrist`, `observation.images.right_wrist` and
`observation.images.right_front`. If your dataset uses a top camera, use the
`top` key under the right arm and `right_top` in the training camera list.
Use the same camera names across training, recording and deployment. For camera
keys that must be remapped, pass `--dataset.rename_map` during recording or
`--rename_map` during deployment when the policy feature names require it.

### 2. Collect demonstrations and train Pi0.5

```bash
lerobot-rlt-record \
  --robot.type=bi_so_follower \
  --robot.id=rlt_follower \
  --robot.left_arm_config.port="/dev/serial/by-id/<LEFT_FOLLOWER>" \
  --robot.right_arm_config.port="/dev/serial/by-id/<RIGHT_FOLLOWER>" \
  --robot.left_arm_config.use_degrees=true \
  --robot.right_arm_config.use_degrees=true \
  --robot.left_arm_config.cameras='{wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<LEFT_WRIST>", width: 640, height: 480, fps: 30, fourcc: MJPG}}' \
  --robot.right_arm_config.cameras='{wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<RIGHT_WRIST>", width: 640, height: 480, fps: 30, fourcc: MJPG}, front: {type: opencv, index_or_path: "/dev/v4l/by-path/<FRONT>", width: 640, height: 480, fps: 30, fourcc: MJPG}}' \
  --teleop.type=bi_so_leader \
  --teleop.id=rlt_leader \
  --teleop.left_arm_config.port="/dev/serial/by-id/<LEFT_LEADER>" \
  --teleop.right_arm_config.port="/dev/serial/by-id/<RIGHT_LEADER>" \
  --teleop.left_arm_config.use_degrees=true \
  --teleop.right_arm_config.use_degrees=true \
  --dataset.repo_id=local/rlt_demos \
  --dataset.root=data/rlt_demos \
  --dataset.single_task="<TASK_DESCRIPTION>" \
  --dataset.episode_time_s=60 \
  --dataset.reset_time_s=10 \
  --dataset.fps=30 \
  --dataset.vcodec=h264 \
  --dataset.push_to_hub=false \
  --dataset.num_episodes=5 \
  --enable_episode_outcome_labeling=true \
  --require_episode_success_label=true
```

Press S to save a successful episode or F to save a failed episode. Add
`--dry_run=true` to review the recording configuration before connecting.
Use a fresh dataset directory for a new session.

Fine-tune Pi0.5 using the collected dataset. If you already have a matching
SFT checkpoint, use its `pretrained_model` directory in the following steps.

```bash
lerobot-train \
  --dataset.repo_id=local/rlt_demos \
  --dataset.root=data/rlt_demos \
  --policy.path="/path/to/pi05_base" \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.push_to_hub=false \
  --batch_size=2 \
  --steps=10000 \
  --save_freq=1000 \
  --eval_freq=0 \
  --output_dir=outputs/rlt_sft \
  --job_name=rlt_sft
```

Train the RL Token encoder and reconstruction decoder with the Pi0.5 SFT
backbone frozen. The example follows the Evo-RLT README settings. Use the
tokenizer saved with the SFT processor or supply its current local snapshot
with `--policy.tokenizer_path`.

```bash
lerobot-train \
  --dataset.repo_id=local/rlt_demos \
  --dataset.root=data/rlt_demos \
  --dataset.video_backend=pyav \
  --policy.type=rlt_token \
  --policy.vla_pretrained_path=outputs/rlt_sft/checkpoints/last/pretrained_model \
  --policy.device=cuda \
  --policy.vla_dtype=bfloat16 \
  --policy.vla_ft_weight=0.0 \
  --policy.rl_token_num_rl_tokens=1 \
  --policy.token_pool_size=0 \
  --policy.camera_keys='["left_wrist","right_wrist","right_front"]' \
  --policy.push_to_hub=false \
  --batch_size=8 \
  --steps=10000 \
  --save_freq=2000 \
  --eval_freq=0 \
  --tolerance_s=0.04 \
  --output_dir=outputs/rlt_token \
  --job_name=rlt_token
```

The token checkpoint is stored under `outputs/rlt_token/checkpoints/last/pretrained_model`.
If the run has no `last` symlink, use the desired numbered checkpoint.

### 3. Build transitions and train the actor-critic

Build the cache with the same SFT checkpoint and the selected RL Token checkpoint.

```bash
lerobot-rlt-build-transition-cache \
  --dataset.repo_id=local/rlt_demos \
  --dataset.root=data/rlt_demos \
  --vla-pretrained-path=outputs/rlt_sft/checkpoints/last/pretrained_model \
  --rl-token-policy-path=outputs/rlt_token/checkpoints/last/pretrained_model \
  --task-instruction="<TASK_DESCRIPTION>" \
  --output-dir=outputs/rlt_cache \
  --chunk-length=10 \
  --frame-stride=2 \
  --batch-size=2 \
  --train-ratio=0.8 \
  --device=cuda
```

The builder writes `chunk_transitions_train.pt` and `chunk_transitions_val.pt`.
Only the last valid action in the terminal chunk of a successful episode
receives reward 1. Wait for the builder to finish before training on the cache.

```bash
lerobot-train \
  --dataset.repo_id=outputs/rlt_cache \
  --policy.type=rlt_ac \
  --policy.vla_pretrained_path=outputs/rlt_sft/checkpoints/last/pretrained_model \
  --policy.rl_token_pretrained_path=outputs/rlt_token/checkpoints/last/pretrained_model \
  --policy.device=cuda \
  --policy.vla_dtype=bfloat16 \
  --policy.camera_keys='["left_wrist","right_wrist","right_front"]' \
  --policy.chunk_length=10 \
  --policy.chunk_exec_steps=10 \
  --policy.phase_mode=always_rl \
  --policy.push_to_hub=false \
  --batch_size=128 \
  --steps=10000 \
  --save_freq=1000 \
  --eval_freq=0 \
  --output_dir=outputs/rlt_ac \
  --job_name=rlt_ac
```

The actor-critic checkpoint can be used directly for deployment and recording.

### 4. Test rollout without recording

```bash
lerobot-rlt-deploy \
  --robot.type=bi_so_follower \
  --robot.id=rlt_follower \
  --robot.left_arm_config.port="/dev/serial/by-id/<LEFT_FOLLOWER>" \
  --robot.right_arm_config.port="/dev/serial/by-id/<RIGHT_FOLLOWER>" \
  --robot.left_arm_config.use_degrees=true \
  --robot.right_arm_config.use_degrees=true \
  --robot.left_arm_config.cameras='{wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<LEFT_WRIST>", width: 640, height: 480, fps: 30, fourcc: MJPG}}' \
  --robot.right_arm_config.cameras='{wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<RIGHT_WRIST>", width: 640, height: 480, fps: 30, fourcc: MJPG}, front: {type: opencv, index_or_path: "/dev/v4l/by-path/<FRONT>", width: 640, height: 480, fps: 30, fourcc: MJPG}}' \
  --policy.path=outputs/rlt_ac/checkpoints/last/pretrained_model \
  --policy.device=cuda \
  --policy.phase_mode=always_vla \
  --task="<TASK_DESCRIPTION>" \
  --fps=30 \
  --duration=5 \
  --dry_run=true
```

Verify camera names, joint order and units. Remove `--dry_run=true` to test
Pi0.5 pass-through. Repeat with `--policy.phase_mode=always_rl` to test the
actor throughout the rollout.

For a comparison within the same rollout, set `--policy.phase_mode=manual`
and run in an interactive terminal. Manual mode starts with Pi0.5. Press
`R` to switch to the RLT actor and press it again to return to Pi0.5. Each
switch clears the current action chunk. The next action is computed from
the current observation. Over SSH, allocate a terminal with `ssh -t`.

After synchronous rollout works, add `--rtc.enabled=true` and
`--rtc.execution_horizon=10` for the RTC test. Watch control latency and
queue refill warnings. Omitting `--duration` gives 10 seconds after connection.
Set `--duration=0` to continue until Ctrl+C.

### 5. Collect replay and train the next round

```bash
lerobot-rlt-record \
  --robot.type=bi_so_follower \
  --robot.id=rlt_follower \
  --robot.left_arm_config.port="/dev/serial/by-id/<LEFT_FOLLOWER>" \
  --robot.right_arm_config.port="/dev/serial/by-id/<RIGHT_FOLLOWER>" \
  --robot.left_arm_config.use_degrees=true \
  --robot.right_arm_config.use_degrees=true \
  --robot.left_arm_config.cameras='{wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<LEFT_WRIST>", width: 640, height: 480, fps: 30, fourcc: MJPG}}' \
  --robot.right_arm_config.cameras='{wrist: {type: opencv, index_or_path: "/dev/v4l/by-path/<RIGHT_WRIST>", width: 640, height: 480, fps: 30, fourcc: MJPG}, front: {type: opencv, index_or_path: "/dev/v4l/by-path/<FRONT>", width: 640, height: 480, fps: 30, fourcc: MJPG}}' \
  --teleop.type=bi_so_leader \
  --teleop.id=rlt_leader \
  --teleop.left_arm_config.port="/dev/serial/by-id/<LEFT_LEADER>" \
  --teleop.right_arm_config.port="/dev/serial/by-id/<RIGHT_LEADER>" \
  --teleop.left_arm_config.use_degrees=true \
  --teleop.right_arm_config.use_degrees=true \
  --policy.path=outputs/rlt_ac/checkpoints/last/pretrained_model \
  --policy.device=cuda \
  --policy.phase_mode=manual \
  --dataset.repo_id=local/eval_rlt_round1 \
  --dataset.root=data/rlt_round1 \
  --dataset.single_task="<TASK_DESCRIPTION>" \
  --dataset.episode_time_s=60 \
  --dataset.reset_time_s=10 \
  --dataset.fps=30 \
  --dataset.vcodec=h264 \
  --dataset.push_to_hub=false \
  --dataset.num_episodes=2 \
  --enable_episode_outcome_labeling=true \
  --require_episode_success_label=true \
  --rlt.enable=true \
  --rlt.online_replay=true \
  --rlt.rl_phase_key_toggles_critical_phase=true
```

Run in an interactive terminal for keyboard controls. Over SSH, allocate a
terminal with `ssh -t`. In full-trajectory mode, press R to enter the RL phase.
Press R again and wait 0.6 seconds for control to return to the VLA. A second
press within that window marks the phase as failed and returns control to the
VLA. S/F finishes and labels the whole episode. With episode outcome labeling
enabled, a nonempty episode that reaches its time limit is saved as a failure
when no outcome was selected. Space toggles manual takeover.
With a matched SO follower and SO leader, policy rollouts mirror the measured
follower joint positions to the leader by default. On takeover, the current
follower pose is held for the first frame, then leader motion is applied
relative to the two poses at handoff. Each SO leader and follower must use
the same joint units. To disable synchronization, pass
`--policy_sync_to_teleop=false`.
Use Left Arrow to discard and rerecord the current episode. Escape stops
recording and discards any unfinished episode without an outcome.
Add `--rlt.start_in_teleop=true` to begin under human control.

For critical-only collection, use a new dataset name and root, replace
`--rlt.rl_phase_key_toggles_critical_phase=true` with
`--rlt.rl_phase_key_toggles_episode=true`, and add
`--rlt.skip_prefix_recording=true`. The first R starts the segment. The next
single or double R saves success or failure. Add `--rlt.rtc_enabled=true`
to enable RTC during collection. Continue a compatible recording with the
original dataset root and `--resume=true`.

With `--rlt.online_replay=true`, recording stages replay inputs for each saved
episode. After the robots disconnect at the end of recording, Pi0.5 encodes
newly staged episodes and any pending episodes from previous sessions in the
same dataset. Wait for
the replay cache to finish writing before training. To retry interrupted
encoding without opening the robot connections, repeat the same record
command with `--resume=true` and `--rlt.replay_finalize_only=true`.

Check that `data/rlt_round1/online_replay` contains
`chunk_transitions_train.pt` and the encoder fingerprint before fine-tuning.

```bash
lerobot-train \
  --dataset.repo_id=data/rlt_round1/online_replay \
  --policy.path=outputs/rlt_ac/checkpoints/last/pretrained_model \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --eval_freq=0 \
  --steps=1000 \
  --save_freq=250 \
  --batch_size=32 \
  --output_dir=outputs/rlt_ac_round2 \
  --job_name=rlt_ac_round2
```

This starts a new optimization run from the previous weights. To resume the
same run with its optimizer state, pass `--resume=true` with its saved
training configuration. Compare the new checkpoint with the baseline using
the rollout commands in Step 4.

For single-arm hardware, use `so101_follower` and `so101_leader`, with the
corresponding direct port, ID and camera flags and a single-arm checkpoint.
Existing automation can still use the `lerobot-rlt-record` manifest presets
(`full`, `collect`, `segment` and `live`). Previously exported `rlt` policy
directories remain loadable. RTC requires an `rlt_ac` policy directory.
