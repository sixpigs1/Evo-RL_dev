# ManiSkill-HAB experiments

HAB owns the household scene, Fetch mobile manipulator, task plan, observations,
subtask progression, collision checks, rewards and success/failure conditions.
The existing experiment runner calls its Gymnasium interface through a thin
`HABEnvironment` subclass of the ManiSkill adapter:

```mermaid
flowchart LR
    L[Shared collect / evaluate / online loop] --> A[Environment protocol: HABEnvironment]
    A --> H[Official SequentialTaskEnv or SubtaskTrainEnv]
    H --> M[ManiSkill scene + Fetch controllers]
    M --> P[SAPIEN / PhysX]
    H --> J[Official task / success / failure judging]
```

This is a parallel environment choice beside MuJoCo and LIBERO. It does not pass
through JointTargetEnv, MujocoRobot or our backend.py. There is no new runner,
replay buffer, algorithm API, task judge or simulator implementation.

## Scope and selection

Use factory `lerobot.experiments.mshab:make_mshab` with:

| Parameter | Meaning / default |
| --- | --- |
| task | tidy_house, prepare_groceries or set_table; default tidy_house |
| subtask | sequential (full task), pick, place, navigate, open or close |
| split | train or val; default val |
| plan_indices | Optional explicit subset of the chosen official plan file; null uses all plans |
| task_plan_path | Optional absolute local JSON/YML path; default official ASSET_DIR path |
| spawn_data_path | Required for single-skill training, resolved from the official default layout if omitted |
| max_episode_steps | Optional episode TimeLimit; default sum of official 200-step skill / 500-step navigation budgets in the plan |
| include_task_progress | Expose current skill as a six-element one-hot observation.task; default true |

The task plan's declared scene builder must match the task and split. Empty,
out-of-range or duplicate plan selections fail explicitly. Single-skill plans
must contain exactly one matching skill. Unsupported task/skill combinations
fail if the official plan/spawn files do not exist; the adapter does not invent
a task such as opening a drawer in TidyHouse.

Underlying scope remains **one PhysX CPU environment**, using the existing
single-environment NumPy loop. CUDA vectorized HAB training is not implemented.
A Linux GPU runner would require a separately designed batched loop; selecting
a GPU string here is rejected. The robot is Fetch with native
pd_joint_delta_pos controls by default, including the mobile base and gripper.
The actual action shape/bounds and frequencies are recorded by the adapter.
In the tested configuration there are 13 normalized controls: seven arm joint
deltas, one gripper position, three head/torso joint deltas, and two base velocity
controls. The controller name does not mean that the base is position-controlled.
This does not reuse the Panda PickCube action dimensions or SO-101 targets.

For more than one scene, the default sets
require_build_configs_repeated_equally_across_envs=False and
randomize_build_configs_per_env=True. A single CPU environment therefore samples
a scene on seeded reconfiguration, instead of always reserving the first scene.
This sampling is not the official GPU-balanced multi-scene evaluation schedule.
For benchmark comparisons, explicitly enumerate/fix plans and seeds and report
coverage, horizons, control settings, observations and success aggregation.

## Native reward and episode semantics

SequentialTask-v0 is the long-horizon evaluation environment. The default adapter
uses its native sparse reward. HAB's normalized_dense option on this class is
subtask progress, not the shaped Pick/Place training reward. Skill-specific
SubtaskTrain-v0 classes default to their native normalized_dense rewards and use
precomputed spawn states. No reward is replaced with our own success classifier.

Official success/fail, skill horizons, cumulative collision force and progressive
checks remain in HAB. terminated and truncated stay distinct, there is no added
autoreset, and final observations reach the shared loop before reset.
info.success is exposed as info.is_success; other diagnostics (subtask,
subtask_type, force, etc.) remain info. Our common summary uses final success,
not the official GPU wrapper's success_once statistic. FetchActionWrapper's
stationary-head/base/torso masks and the official depth/frame-stack wrappers are
not silently applied; this is a native-action, selected-state/RGB interface.

## Policy observations and language

The default float32 observation.state explicitly selects native agent.qpos,
agent.qvel, extra.tcp_pose_wrt_base, extra.obj_pose_wrt_base,
extra.goal_pos_wrt_base and extra.is_grasped. This includes **privileged object
and goal state**, recorded in spec. observation.task optionally encodes
pick/place/navigate/open/close/complete in that order. Task progression is also
privileged; disable it explicitly if it is inappropriate for your policy.

For a visual policy use obs_mode=rgb, enable a renderer, set
state_keys=["agent.qpos", "agent.qvel"] and include_task_progress=false, and
select the desired native cameras. RGB uses the existing HWC uint8 path. No
object truth or scene metadata is implicitly concatenated. This still does not
reproduce the official depth-policy observations and preprocessing. Depth,
frame stacking and official checkpoints are outside this initial adapter.

The strings tidy_house etc. select tasks. They are not automatically language
instructions l. No text encoder or generated natural-language task prompt is
introduced. Algorithm plugins choose which observation keys to consume; the
minimal LinearBC smoke uses observation.state and ignores observation.task.

## Installation and resources

Keep HAB separate from a working robot runtime. This integration pins the
upstream HAB revision e9ff3d23496d38e4431c8d913e147ffa007f7f72. Upstream's README
recommends its ManiSkill mshab branch; our installation/testing must therefore
state the actual ManiSkill version rather than assume every newer release works.

```sh
python3.11 -m venv .venv-mshab
. .venv-mshab/bin/activate
python -m pip install 'mani_skill-nightly==2026.8.2.400' 'sapien==3.0.3' \
  'torch==2.7.1' 'torchvision==0.22.1' 'packaging<26' \
  'mshab @ git+https://github.com/arth-shukla/mshab.git@e9ff3d23496d38e4431c8d913e147ffa007f7f72'
export PYTHONPATH=src
export MS_ASSET_DIR=/absolute/path/to/hab-assets
```

A complete project runtime may alternatively install `.[mshab]`; it is optional
and never imported by an unselected MuJoCo/plain-ManiSkill environment.

Download assets **before** noninteractive experiments. In a new empty asset
root, use the official downloader in this order:

```sh
python -m mani_skill.utils.download_asset ycb
python -m mani_skill.utils.download_asset ReplicaCAD
python -m mani_skill.utils.download_asset ReplicaCADRearrange
```

Do not re-download ReplicaCAD over a populated asset root without checking the
official downloader's replacement behavior; it can remove the existing target
folder including rearrange. These are simulation assets, not the optional
~490 GB demonstration datasets. Task files normally live under
$MS_ASSET_DIR/data/scene_datasets/replica_cad_dataset/rearrange/task_plans/TASK/SUBTASK/SPLIT/all.json.
Skill spawn files live under the analogous spawn_data path.

For provenance, the environment spec hashes the plan file, optional spawn file,
and installed HAB Python source, and records selected indices/scene builder.
It does **not** hash every scene mesh implicitly. Declare the external asset
root in each stage.inputs when results require complete asset tracking. Changes
to packages, code and recorded specs are rejected by existing strict resume.
Only use trusted official spawn/checkpoint files: upstream loads Torch/pickle
spawn states.

On this Mac, use the same per-process MoltenVK/Vulkan-loader variables as the
plain ManiSkill runtime (see maniskill_experiments.md). No shell-startup edits
or GPU PhysX support are introduced.

## Workflow and validation

```sh
python -m lerobot.experiments --config examples/experiments/mshab_smoke.json --dry-run
python -m lerobot.experiments --config examples/experiments/mshab_smoke.json --run-dir outputs/experiments/hab_first
python -m lerobot.experiments --config examples/experiments/mshab_smoke.json --run-dir outputs/experiments/hab_first --resume
```

The sample uses **val plan index 0 and four steps**, collects random actions,
runs four LinearBC updates and evaluates on an independent seed. It checks the
plumbing, not successful household behavior or official benchmark performance.
Remove the smoke subset/time cap and supply a suitable policy and evaluation
schedule for research comparisons. Do not train on val scenes for a claimed
benchmark score; the smoke intentionally does so only to minimize test assets.

The inherited snapshot strategy is verified seeded episode replay. It checks
native HAB state (including its task state), selected observations and last
result after reconstruction; mismatches reject exact resume. Replay cost grows
with episode length, so it is a correctness baseline, not a high-throughput
long-horizon training mechanism. No cross-hardware determinism guarantee is made.

```sh
python -m pytest tests/experiments/test_mshab.py --noconftest -o addopts='' -p no:cacheprovider -q
EVO_RUN_MSHAB=1 python -m pytest tests/experiments/test_mshab_integration.py --noconftest -o addopts='' -p no:cacheprovider -q
```

The optional actual-physics tests exercise all three task families, the Pick training environment, replay and
the following transition, selected RGB, the shared collect/train/evaluate
pipeline and completed-stage resume. See the main-folder Chinese implementation
report and retained validation evidence for the actual results and limits.

## Official sources

- [HAB source and setup](https://github.com/arth-shukla/mshab)
- [SequentialTaskEnv](https://github.com/arth-shukla/mshab/blob/main/mshab/envs/sequential_task.py)
- [Task plan loader](https://github.com/arth-shukla/mshab/blob/main/mshab/envs/planner.py)
- [Official baseline wrappers](https://github.com/arth-shukla/mshab/blob/main/mshab/envs/make.py)

## Verified on 2026-12-18

On this Apple M1 Mac, all 68 experiment tests passed, including the six new real
HAB checks and five existing real ManiSkill checks. Three HAB val plan-0
scenes, actual Fetch control, 64x64 RGB, verified replay/next transitions, Pick
spawn/dense reward, and the shared workflow/completed-stage resume were exercised.
The local smoke assets are a subset, not complete train/val benchmark coverage.
See the retained validation evidence for CLI results and exact package versions.
