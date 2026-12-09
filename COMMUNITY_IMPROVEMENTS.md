# 社区改进与集成分支使用说明

功能编号沿用社区文章，社区参考提交为 `ee98918`。以下验证表记录 `community_improve` 合并前的状态。

| 编号 | 当前改动 | 已验证 / 待验证 |
|---|---|---|
| 1 | 增加远程 HIL 纯推理和录制入口。客户端读观测、执行动作并处理接管，服务端加载策略。服务端已注册 Evo-1 | 已检查入口和语法。Evo-1 checkpoint 的本地/远程输出一致性及真机录制待测 |
| 2 | 按队列余量在后台请求下一块；对齐控制步后融合重叠动作；策略重置后丢弃旧请求响应 | 已做队列融合、过期动作和重置的隔离验证。网络延迟下的实际控制频率待测 |
| 6 | 新增 LeRobot v3 数据集起始静止段分析与裁剪，支持指定检测字段和维度 | 已检查合成数据上的裁剪位置和 CLI。实际数据集的视频重写及时间对齐待测 |
| 4.1 | ACP 训练提示词按逐帧优势标签分配 | 已接入公共训练入口；完整训练待验证 |
| 4.2 | Evo-1 和 π0.5 逐步速度 CFG | 真实 checkpoint 和远程链路待验证 |

## 1、2 · 远程 HIL 推理和录制

以下用 Linux / WSL 的 Bash。两端都在本分支对应的 LeRobot 环境里运行。用 `python -m` 可避免调用到其他环境里的命令行入口。

**服务端终端**（模型所在机器）：

```bash
python -m lerobot.async_inference.policy_server --host=127.0.0.1 --port=8000 --fps=30
```

**真机端终端 A**（服务端在另一台机器时）：将 `user@policy-server` 替换为服务端 SSH 地址，运行后保持该终端打开。

```bash
ssh -N -L 8000:127.0.0.1:8000 user@policy-server
```

**真机端终端 B**：以下沿用原 README 的 SO-101 单臂示例。先按[硬件配置](README.md#hardware-setup)验证遥操作，再把已验证的端口、校准 ID 和相机配置填入命令。双臂用户可直接用同节的双臂参数替换整个 `hardware` 数组。其他已支持的设备也可沿用自己的遥操作参数。

```bash
# 替换成设备的稳定路径、服务端可读取的 checkpoint，以及模型训练时使用的任务指令。
FOLLOWER_PORT='/dev/serial/by-id/<SO101_FOLLOWER_PORT>'
LEADER_PORT='/dev/serial/by-id/<SO101_LEADER_PORT>'
CHECKPOINT=/path/to/pretrained_model
TASK="Pick up the object"
POLICY_TYPE=pi05
# 相机键 front、分辨率和帧率均为示例，请与 checkpoint 的观测配置对齐。
CAMERAS='{front: {type: opencv, index_or_path: /dev/v4l/by-path/<CAM_PATH>, width: 640, height: 480, fps: 30}}'

hardware=(
  --robot.type=so101_follower "--robot.port=$FOLLOWER_PORT" --robot.id=my_so101_follower
  "--robot.cameras=$CAMERAS"
  --teleop.type=so101_leader "--teleop.port=$LEADER_PORT" --teleop.id=my_so101_leader
)
remote=(
  --server_address=127.0.0.1:8000 "--policy_type=$POLICY_TYPE"
  "--pretrained_name_or_path=${CHECKPOINT:?}" --policy_device=cuda
  --inference_mode=select_action_buffered_async --actions_per_chunk=50
  --chunk_size_threshold=0.5 --aggregate_fn_name=conservative
)
```

纯推理（不写数据，示例运行 30 秒）：

```bash
python -m lerobot.scripts.lerobot_human_inloop_remote_infer \
  "${hardware[@]}" "${remote[@]}" "--task=${TASK:?}" --fps=30 --control_time_s=30
```

HIL 试录（选择新的输出目录，示例只录一条，不上传）：

```bash
python -m lerobot.scripts.lerobot_human_inloop_remote_record \
  "${hardware[@]}" "${remote[@]}" "--dataset.single_task=${TASK:?}" \
  --dataset.repo_id=local/hil_trial --dataset.root=outputs/hil_trial \
  --dataset.fps=30 --dataset.num_episodes=1 --dataset.episode_time_s=60 \
  --dataset.push_to_hub=false
```

默认按 `i` 切换人工接管；录制时用 `s` / `f` 标记成功 / 失败。当前远程录制入口会开启主从臂策略同步。策略控制期间若异步队列耗尽，该周期会等待动作，录制时会跳过该帧。

| 参数 | 怎样选 |
|---|---|
| `inference_mode` | 纯推理默认 `select_action_buffered`，队列耗尽时补块。远端录制默认 `action_chunk`，使用共享动作队列。`select_action_buffered_async` 提前补块；`select_action` 每次请求一个动作 |
| `actions_per_chunk` | 每次最多返回的动作步数；实际长度还受策略内部队列限制 |
| `chunk_size_threshold` | 剩余步数除以配置的块长，小于等于该比例时启动异步请求。设为 0.5、块长 50 时，对应剩余 25 步 |
| `aggregate_fn_name` | 同一控制步的旧/新动作权重分别为：`conservative` 70/30，`average` 50/50，`weighted_average` 30/70，`latest_only` 0/100 |

### 集成分支的公共动作队列

本地录制通过 `--async_policy_inference=true` 选择策略动作块控制。远端 HIL 通过远端入口和 `--policy_type` 选择模型。在 `action_chunk` 模式下，两端沿用相同的控制步逻辑。

| 选项 | 行为 |
|---|---|
| `async_inference.prefetch` | 默认后台补块。设为 false 时，用完当前块后同步请求。 |
| `async_inference.refill_steps`、`blend_steps` | 分别控制预取阈值和重叠融合步数。融合默认线性递增，0 步关闭融合。 |
| `async_inference.smoothing_action_names` | 默认空列表。对指定关节的绝对目标做块内三点滤波。Evo-1 的旧模型内滤波参数也可单独使用。 |
| `async_inference.record_diagnostics` | 默认开启，远端或本机 HIL 录制均可关闭逐尝试 JSONL。 |

相对动作 π0.5 在预处理器缓存当前观测的关节位置，在反归一化后恢复绝对目标，再由客户端进行滤波或融合。开启相对动作进行新的 SFT 时，训练入口按 episode 内动作块与锚点状态计算归一化统计，按 `relative_exclude_joints` 保留夹爪绝对值。普通 SFT 默认使用绝对动作。

## 4.1 · 优势条件策略训练

数据集须包含逐帧整数 0/1 优势标签。沿用对应策略的 `lerobot-train` 命令，追加以下 Bash 参数：

```bash
--acp.enable=true \
--acp.indicator_field=complementary_info.acp_indicator \
--acp.indicator_dropout_prob=0.1 \
--acp.tag_negative_prompts=false
```

将 indicator_field 换为数据集中的实际列名。正样本以 90% 概率追加 `Advantage: positive`，其余使用原任务；负样本使用原任务。全部样本参与原动作损失。普通 SFT 使用 `--acp.enable=false`（默认）。旧配置如需复现实验，请显式设置 `tag_negative_prompts=true` 并指定原 dropout 概率，此时正负标签都参与 dropout。

提示词在策略预处理前生成。π0.5 将任务与状态合成 tokenizer 输入；Evo-1 使用策略配置的 `task_field`，缺失时回退到 `task`。后续接入语言条件策略时，预处理器须保留选定文本字段，且策略训练时须实际消费它。此处的 dropout 独立于推理阶段的 CFG。

## 4.2 · 推理时使用速度 CFG

本地 HIL 录制、远程 HIL 推理或录制命令均可追加：

```bash
--acp_inference.enable=true \
--acp_inference.use_cfg=true \
--acp_inference.velocity_cfg=true \
--acp_inference.cfg_beta=1.5
```

两端使用支持该选项的同版代码。使用学过正优势条件的 checkpoint。每个采样步在相同动作和时间上计算两路速度；系数 0 选择基础任务，1 选择 positive 条件，1.5 为外推示例。两个端点仅执行一路动作专家。关闭 velocity_cfg 会恢复动作级 CFG；只开启 enable 会直接使用 positive 条件。π0.5 内部 RTC 与速度 CFG 不可同时启用，客户端异步预取使用独立的配置。

新增模型须实现 `predict_action_chunk_with_velocity_cfg(base_batch, positive_batch, *, beta)`，返回普通动作块相同形状及归一化空间的张量。HIL 单步执行沿用策略的 `_action_queue` 和 `n_action_steps`。

## 6 · 分析和裁剪起始静止段

在能读取**本地完整 LeRobot v3 数据集**的机器上运行。把 `SOURCE` 改为包含 `meta/info.json` 的目录。先生成分析报告：

```bash
SOURCE=/path/to/source_dataset
trim_args=(
  --source "$SOURCE" --motion-feature action
  --motion-threshold 0.01 --min-moving-frames 5 --keep-static-seconds 1
)
python -m lerobot.scripts.lerobot_trim_dataset "${trim_args[@]}" \
  --analysis-only --report-dir outputs/trim_report
```

工具逐帧计算选定维度相对本 episode **首帧**的最大绝对偏移。连续 5 帧超过阈值时，以这段的第一帧作为起步点，保留起步前 1 秒。没有检测到持续运动的 episode 会完整保留。阈值以原字段单位计，`0.01` 是社区默认值，当各维度使用不同单位时，可按维度分别分析并设置相应阈值。

- 打开 `episode_trim_plan.csv` 看每条的 `motion_found`、`first_sustained_motion_frame`、`trim_frames` 和 `output_frames`；`summary.json` 给出总帧数和预计裁剪量。
- `--motion-feature` 可指定数据集中实际存在的数值字段；希望用实际下发动作时，先核对 `meta/info.json` 中该字段的完整名称。
- `--dimensions 0 1 2` 表示仅用从零计数的前 3 个分量检测起步。省略时使用全部分量。这个选项只影响检测，输出仍保存完整动作和观测。

核对计划后，用相同参数生成新数据集：

```bash
python -m lerobot.scripts.lerobot_trim_dataset "${trim_args[@]}" \
  --output-dir outputs/dataset_trimmed --output-repo-id local/dataset_trimmed \
  --report-dir outputs/trim_report --vcodec h264
```

目标目录应位于源数据集外且尚未存在。重写先生成同名的 `.incomplete` 目录，全部完成后改为正式名称。首次对真实数据运行后，应核对输出总帧数与报告一致，并抽查各相机视频的第一帧、对应动作和接管标记。

## 代码位置

- 远程控制和异步队列：[远程推理客户端](src/lerobot/scripts/lerobot_human_inloop_remote_infer.py)、[策略服务端](src/lerobot/async_inference/policy_server.py)。
- HIL 数据写入：[远程录制入口](src/lerobot/scripts/lerobot_human_inloop_remote_record.py)、[录制循环](src/lerobot/scripts/recording_loop.py)。
- 数据清洗：[裁剪算法和重写逻辑](src/lerobot/datasets/trim.py)、[命令行和分析报告](src/lerobot/scripts/lerobot_trim_dataset.py)。
