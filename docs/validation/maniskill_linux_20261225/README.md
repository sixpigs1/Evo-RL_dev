# ManiSkill Linux 专家检查与修复报告

日期：2026-12-25。

本次已通过 SSH 在目标 Ubuntu 主机执行检查、修复和真实专家测试。10 位可运行专家各完成两轮测试，每轮使用相同的 10 个种子；最终轮共 100 回合，成功 88 回合。DrawTriangle 和 DrawSVG 的原始 segfault 已通过原生对照定位，并由渲染配置避开；随后发现固定版本的官方 PandaStick 规划器存在构造参数错误，按要求暂时跳过这两位专家。

两项绘画专家均完成 **0 个专家回合**。场景创建检查通过不能代替专家验证，也不能将它们记成 0% 或 100% 的任务成功率。

## 1. 最终结果

主要统计来自 [最终轮原始结果](maniskill-final-10-20261225/results.json)。每位可运行专家固定测试种子 `0..9`，每个种子执行一次，不以补测成功替换失败回合。

| 任务 | 机器人 | 成功/回合 | 成功率 | 失败种子或阻塞 |
| --- | --- | --- | --- | --- |
| PickCube-v1 | panda | 10/10 | 100% | — |
| PushCube-v1 | panda | 9/10 | 90% | 9 |
| StackCube-v1 | panda | 10/10 | 100% | — |
| PlaceSphere-v1 | panda | 10/10 | 100% | — |
| PegInsertionSide-v1 | panda_wristcam | 4/10 | 40% | 0、1、3、5、7、8 |
| PlugCharger-v1 | panda_wristcam | 8/10 | 80% | 1、7 |
| PullCube-v1 | panda | 10/10 | 100% | — |
| PullCubeTool-v1 | panda | 9/10 | 90% | 8 |
| LiftPegUpright-v1 | panda | 10/10 | 100% | — |
| StackPyramid-v1 | panda | 8/10 | 80% | 0、3 |
| DrawTriangle-v1 | panda_stick | 未完成回合 | 不适用 | 上游规划器构造错误 |
| DrawSVG-v1 | panda_stick | 未完成回合 | 不适用 | 同上 |

第一轮也保存了 10 位操作专家各 10 回合的结果。两轮的每任务成功数和失败种子均一致，见 [校验记录](verification.json)。由于重复的是相同种子，不能把它们解释为每任务 20 个独立随机样本。本文以最终代码版本上的第二轮为主，另有 6 次专门的失败回合诊断复测。

这些是小样本、固定种子的专家参照检查，不是正式 benchmark 排名。除绘画任务恢复为官方默认长度外，当前套件仍采用项目中的操作任务回合上限：通常 500 步，StackPyramid 为 1200 步。

## 2. 绘画 segfault 的定位与处理

### 2.1 原生对照复现

诊断子进程只使用 Gym、ManiSkill 和 SAPIEN，不导入 Evo-RL 环境适配器，也不调用 MPlib。它分别检查单环境、双环境和强制重新构建场景。

| 原生任务与配置 | 检查 | 结果 |
| --- | --- | --- |
| DrawTriangle，`render_backend=none` | 两个存活环境，每个强制重建两次 | 约 225.98 秒后 SIGSEGV，返回码 -11 |
| DrawSVG，`render_backend=none` | 单环境首次创建 | 约 227.72 秒后 SIGSEGV，返回码 -11 |
| DrawTriangle，`render_backend=gpu` | 两个存活环境，每个强制重建两次 | 通过，约 2.32 秒 |
| DrawSVG，`render_backend=gpu` | 同上 | 通过，约 2.67 秒 |

完整记录见 [原生后端对照](drawing-renderer-matrix-20261225/results.json) 和同目录日志、探针脚本。早期探针没有强制重建，DrawTriangle 创建成功，而 DrawSVG 达到 180 秒超时；这份早期记录也原样保留，不能替代后面的完整对照。

崩溃位于上游绘画场景的 `sapien.render.RenderMaterial` 创建路径。精确的 C++ 内部根因未继续调试；当前证据足以将问题范围收敛到绘画任务在 `none` 渲染后端下的原生资源构建路径。

适配器现在默认采用 `render_backend=auto`：两个绘画任务选择 `gpu`，其他状态观测任务继续选择 `none`。绘画套件也显式配置 `gpu`；显式要求绘画任务使用 `none` 时会提前报出可读错误，避免进入已复现的异常路径。

这里的 GPU 指渲染资源后端。物理仍为 `physx_cpu`、单环境，观测仍为 `state_dict`；不打开查看窗口，也不请求相机帧。

### 2.2 修正回合长度

原配置将 DrawTriangle 和 DrawSVG 的回合上限设置为 1500/5000 步，但固定版本只分别预分配了 300/1000 个墨点。未成功的回合继续执行，会面临索引越界。

本次将示例与真实集成测试改为官方默认回合长度：DrawTriangle 300 步、DrawSVG 500 步。适配器还会检查回合上限是否超过任务实际 `MAX_DOTS`，在创建原生环境前拒绝无效配置。没有增加墨点、修改几何或放宽成功标准。

### 2.3 后续上游阻塞，按要求跳过

场景创建稳定后，两个真实官方专家都在 `PandaStickMotionPlanningSolver` 构造时退出：

```text
TypeError: BaseMotionPlanningSolver.__init__() takes from 2 to 8 positional arguments but 9 were given
```

固定版本中，PandaStick 子类仍传递 `visualize_target_grasp_pose`，父类签名却已不接受这个参数。用 `PandaStickMotionPlanningSolver(object())` 即可复现同一错误，无需任何环境或动作执行。

证据见 [构造器签名与最小复现](runtime-audit-20261225/metadata.json)、[DrawTriangle 专家日志](maniskill-drawing-10-20261225/drawtriangle.log)、[DrawSVG 专家日志](maniskill-drawing-10-20261225/drawsvg.log)。这两次启动均在第一个专家回合完成前失败。

按“涉及 ManiSkill 自身问题先跳过”的要求，本次保留第三方版本和源码，将两项明确记录为上游阻塞。GPU 场景对照通过，并不证明绘画专家已经完成整条轨迹或 10 回合验证。

## 3. 位姿初始化修复

修复在项目自己的 [maniskill_compat.py](../../../src/lerobot/experiments/maniskill_compat.py) 中实现，并由现有 ManiSkill 适配器调用：

- 为 PlaceSphere 的球和容器、PullCube 的目标标记、PullCubeTool 的方块和工具补充构建位姿。
- 为 PullCubeTool、StackPyramid、DrawSVG 补充显式机器人底座位姿。DrawTriangle 已有上游底座位姿，继续使用原实现。
- 通过每实例任务子类和临时场景构建器工厂实现。构建结束或异常时均恢复工厂，已有的上游位姿得到保留。
- 上游回合初始化仍负责实际随机位置；任务奖励和成功判据继续使用原实现。

兼容补丁限定到已检查的 ManiSkill nightly 版本，并记录在环境规格的 `initial_pose_compatibility` 中。没有修改安装目录、全局任务注册表或第三方库。

实际验证覆盖全部 12 个场景：比较修复前后相同种子的观测、原生物理状态和下一步结果，全部通过，数值容差为 `1e-6`；同时检查修复后的构建日志没有原先的位姿或机器人不匹配警告。

见 [12 项真实初始化检查日志](initial-poses-final-20261225/pytest.log)。其中出现的弃用警告来自测试故意创建的未修复对照环境。最终专家运行日志扫描没有找到原先两类构建警告，见 [校验记录](verification.json)。

## 4. 任务与机器人匹配

PegInsertionSide 和 PlugCharger 的上游任务声明支持 `panda_wristcam`。原来的普通 `panda` 配置会触发警告，并可能跳过机器人专属初始化。

本次同步修改了自动专家注册和示例配置。环境创建前还会核查原生任务的机器人支持声明，遇到不匹配时明确拒绝。

[12 项机器人审计](runtime-audit-20261225/task-robot-audit.json) 全部匹配：8 项 Panda、2 项 Panda WristCam、2 项 Panda Stick。绘画任务的固定版本把支持列表写在类型注解中，审计记录明确标记了这一来源。

## 5. 失败专家重点检查

以下量化信息来自额外的诊断复测，不替换最终轮统计。每次都保存了具体动作，并核对实际最终状态与专家规划轨迹的指纹一致；见 [完整诊断](failure-diagnostics-20261225/results.json) 和 [判据分析](failure-analysis.json)。

### 插销：4/10，优先处理

失败种子为 0、1、3、5、7、8。复测种子 0 和 1 均再次失败，脚本返回状态为 `completed`，但直到 500 步仍未成功。

两例的插销头在孔坐标系中的 X 分别约为 -101.82 mm、-97.57 mm，任务要求 X 至少达到 -15 mm，仍分别差约 86.82 mm、82.57 mm；Y/Z 已落在原生成功判据允许范围内，插销仍被夹持。

这些证据说明这两个样例主要没有达到插入深度。后续应检查抓取后的坐标变换、插入目标和接触过程，而不是把 `completed` 直接理解为成功。这里尚未确定导致深度不足的控制原因。

### 插充电器：8/10

失败种子为 1、7。种子 1 复测再次失败：位置误差约 17.53 mm，超过 5 mm 阈值；角度误差约 0.2324 rad，超过 0.2 rad 阈值。

上游脚本有若干中间移动未检查返回值。因此最终 `planning_status=completed` 不能单独证明所有中间规划均成功。后续应分段检查接近、抓取、对准与插入。

### StackPyramid：8/10

失败种子为 0、3。种子 0 复测再次失败：底层两个方块的 XY 间距约 63.05 mm，超过原生判据约 61.57 mm 的上限，超出约 1.48 mm。

这指出了一个具体的底座摆放精度问题。该解释针对已诊断的种子 0；种子 3 保留为下一步检查对象。

### PushCube：9/10；PullCubeTool：9/10

分别在种子 9、8 失败，额外复测也再次出现 `screw plan failed`，专家状态为 `planner_failed`，最后到达 500 步上限。

它们属于已明确报告的规划失败，需要下一步检查失败的运动段与规划目标。原始失败回合和动作均已保留。

## 6. 验证范围与环境

| 检查 | 实际结果 |
| --- | --- |
| 最终常规回归 | 97 passed，48 个需显式开启的物理用例跳过 |
| 全部场景初始化与下一步等价 | 12 passed |
| 可运行官方专家真实集成与完整流程/恢复 | 11 passed，2 项绘画用例明确排除 |
| 最终操作专家成功率 | 10 个任务各 10 回合，共 88/100 成功 |
| 第一轮操作专家检查 | 同样 100 回合；成功数和失败种子与最终轮一致 |
| 失败诊断复测 | 6 回合，全部验证最终轨迹指纹，独立于成功率统计 |
| 任务机器人声明审计 | 12/12 匹配 |
| 已检查上游文件完整性 | 76 个源码/二进制记录全部与安装 RECORD 一致 |
| 依赖检查 | No broken requirements found |

常规回归的跳过数包含真实专家等可选用例；其中已具备运行条件的用例在随后独立执行。真实集成通过主要表示接口、动作和回放一致性，不保证每个任务成功，任务能力应看上表的最终回合统计。

完整流程检查覆盖专家采集、专家参考评估、4 次 BC 更新、模型评估以及完成阶段恢复。它是缩短的链路验证，不表示 BC 已学会任务；对应数据和模型也保存在归档中。

实际环境为 Ubuntu 22.04.5 LTS、x86_64、RTX 4090、NVIDIA 驱动 580.95.05。Python 3.11.18，ManiSkill nightly 2026.8.2.400、SAPIEN 3.0.3、MPlib 0.1.1、CPU Torch 2.7.1、NumPy 1.26.4。完整清单见 [运行审计](runtime-audit-20261225/metadata.json)。

MPlib 0.1.1 没有已接入的全局规划器随机种子接口。相同种子的这两轮结果一致是本次观察，不应扩大为跨运行、跨机器的完全确定性保证。

## 7. 代码和运行位置

本地独立修复分支：`fix/maniskill-linux-validation-20261225`。

最终实测提交：`005d158334dd1819918c9f411afc183e4de16d72`；检查点：`checkpoint/linux-validated-20261225`。前一轮操作专家实测提交为 `dc2e6e3`。

后续归档提交只整理文档、证据和两处格式。格式整理前后的 Python AST 完全相同，见 [等价记录](source_format_equivalence.json)。

Linux 修复目录：

```text
/home/MINT-Minhang/work/ZhenZheng/Evo-RL_maniskill_validation_20261225
```

原目录 `Evo-RL_dev` 保持 `b0879a2`，工作区干净。GitHub 的 `feat/algorithm-experiments` 也仍为原提交；本次修复尚未推送。合作者分支的 3 个 LIBERO 提交仍待单独合并检查。

后续需要运行已验证的可用专家套件时，在 Linux 修复目录激活原环境后使用新的输出目录：

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
python examples/experiments/validate_maniskill_experts.py \
  --episodes 10 \
  --output outputs/validation/maniskill-next-10 \
  --skip DrawTriangle-v1 \
  --skip DrawSVG-v1 \
  --skip-reason 'Pinned upstream PandaStick constructor TypeError; see Linux validation report'
```

原始全覆盖 JSON 仍保留两项绘画任务，直接执行它会在该上游构造器处失败；这里的显式跳过命令用于当前已确认的版本。

## 8. 证据阅读入口

- [最终统计与每任务失败种子](maniskill-final-10-20261225/results.json)：主要结论。
- [失败诊断与动作文件](failure-diagnostics-20261225/results.json)：同目录有各复测回合的 NPZ 动作轨迹。
- [渲染后端对照](drawing-renderer-matrix-20261225/results.json)：包含两次原生 SIGSEGV 和 GPU 对照。
- [上游构造器最小错误](runtime-audit-20261225/metadata.json)：无需环境即可复现。
- [初始化测试日志](initial-poses-final-20261225/pytest.log)、[常规回归](final-checks-20261225/contracts.log)、[真实集成](final-checks-20261225/official-experts.log)。
- [完整流程产物](final-checks-20261225/workflow/manifest.json)：包括数据集、模型、指标与阶段汇总。
- [校验汇总](verification.json)、[文件哈希清单](sha256s.json)。

远端原始归档取回后的 SHA256 为 `5a2c5e8ff9c9bc1d13938ed7cc0abec092b1dce959f5803c60771a11c942b7af`，已与远端核对。本文、判据分析和格式等价记录是随后补充的说明文件，不包含在该原始 tar 包内。

归档保留了原始绝对路径和来源校验信息。它用于审阅，不应把移动后的目录直接当作可恢复运行；继续测试应使用原运行目录、匹配的实测提交与环境，或创建新的运行目录。

下一步建议先讨论插销专家的可靠性，再检查充电器对准、StackPyramid 摆放精度及两项规划失败。当前结果尚不适合将所有轨迹都默认视为成功专家示范。
