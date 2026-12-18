# ManiSkill experiments

Select `lerobot.experiments.maniskill:make_maniskill` using the existing
environment factory. The same Environment protocol, runner, algorithms, loops,
NPZ data, metrics and checkpoint mechanism are reused. No second runner or
central simulator switch is introduced. Importing the MuJoCo adapter does not
import ManiSkill or SAPIEN.

## Native API and scope

ManiSkill follows Gymnasium: `gym.make`, `reset(seed=...)`, and
`step(action) -> observation, reward, terminated, truncated, info`. Its native
results are usually batched Torch tensors, including when num_envs=1. The official
CPUGymWrapper removes the batch and returns NumPy. We use it with
ignore_terminations=False and record_metrics=False, retaining native episode
rules without introducing additional wrapper metric state.

This adapter supports **one PhysX CPU environment**, num_envs=1 and
sim_backend=physx_cpu. GPU batching is rejected rather than pretending the
single-environment NumPy loop is a vectorized GPU pipeline.

Defaults: PickCube-v1, Panda, pd_joint_delta_pos, normalized_dense, and 50 steps.
The controller/reward/robot can be selected directly. The native action must be a
1D finite Box. In the default Panda configuration its eight elements are seven
joint controls plus one gripper control. They are **not** SO-101/PiPER absolute
follower targets. Bounds and the controller name are recorded in spec. The adapter
checks/clips the submitted action and records it as info.executed_action. The
existing on-policy loop refuses modified actions, protecting cached likelihoods.
The specification also records the effective physics/render backend and native
simulation/control frequencies, including platform overrides of requested settings.

## Install and run

The tested dependency pair is mani_skill-nightly==2026.8.2.400 and sapien==3.0.3.
The optional `maniskill` extra declares this pair. In a compatible complete
project runtime, use `pip install -e '.[maniskill]'`. A small isolated simulator
runtime can instead use Python 3.11 and run this checkout on PYTHONPATH:

```sh
python3.11 -m venv .venv-maniskill
. .venv-maniskill/bin/activate
python -m pip install 'mani_skill-nightly==2026.8.2.400' 'sapien==3.0.3' \
  'torch==2.7.1' 'torchvision==0.22.1' 'packaging<26'
export PYTHONPATH=src
python -m lerobot.experiments --config examples/experiments/maniskill_bc.json --dry-run
python -m lerobot.experiments --config examples/experiments/maniskill_bc.json --run-dir outputs/experiments/maniskill_first
python -m lerobot.experiments --config examples/experiments/maniskill_bc.json --run-dir outputs/experiments/maniskill_first --resume
```

The sample uses bounded RandomActions to collect 16 transitions, fits the existing
LinearBC for 20 updates, and evaluates on two independent seeds. RandomActions is
an integration/reference policy, not an expert; this workflow does not establish
a qualified learned policy.

PickCube's Panda models are bundled in the package. Other tasks may require
ManiSkill's official asset downloader. Download before a noninteractive workflow,
and declare local external asset directories in stage.inputs so they are hashed.
Package versions/settings do not fingerprint every separately downloaded asset.

### macOS

The upstream Mac guide recommends the nightly distribution. The tested nightly
forces a Mac-compatible renderer even when render_backend=none was requested.
A state-only task therefore still required Vulkan/MoltenVK on this Mac. These
small Homebrew packages were sufficient; the full Vulkan SDK was not needed:

```sh
brew install molten-vk vulkan-loader
export VK_ICD_FILENAMES="$(brew --prefix molten-vk)/etc/vulkan/icd.d/MoltenVK_icd.json"
export DYLD_LIBRARY_PATH="$(brew --prefix vulkan-loader)/lib:$(brew --prefix molten-vk)/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
```

Use those variables only in the simulator shell/process. This integration does
not modify shell startup or global Python packages. Linux uses its own Vulkan
installation. macOS GPU-parallel physics is not supported by this adapter.

## Observation boundary

Supported obs_mode values are state_dict and rgb. Flat `state` is refused because
it hides the provenance of privileged task features inside a single vector.
Default state_keys are agent.qpos and agent.qvel: robot proprioception only,
flattened into float32 observation.state (18 values for the default Panda).
Task-specific extra fields and sensor calibration are not automatically exposed.
Additional dotted paths must be selected explicitly. Non-agent selections are
marked privileged in spec. This convention is not a security sandbox or a proof
that arbitrary custom tasks never put privileged values in agent fields.

With obs_mode=rgb and an enabled renderer, sensor_data.<camera>.rgb becomes
observation.images.<camera>, HWC uint8. cameras can select names; otherwise all
available RGB sensors are exposed. Depth/segmentation/pointcloud are not silently
flattened. Missing fields, nonfinite state and schema changes fail clearly.
Plugins retain responsibility for model-specific preprocessing.

## Rewards and episodes

The native scalar reward is preserved. Success does not overwrite a dense reward
with 0/1. info.success is also exposed as info.is_success for the common summary;
other original info is retained outside policy observations. Native fail and
unsuccessful truncation produce task_failure/timeout diagnostics.

Termination and truncation remain distinct; there is no added autoreset or forced
success termination. The terminal observation is returned before the shared loop
resets. Summaries use the common runner's final-success convention rather than
ManiSkill's success_once aggregate.

## State restoration: verified episode replay

ManiSkill exposes get_state_dict/set_state_dict, but task-specific goals, RNG,
counters and controller history may require additional restoration. Saving only
rigid-body poses would not establish complete resumability.

The existing state_dict/load_state_dict protocol therefore uses a deliberate CPU
baseline: save the episode seed, global RNG at reset, executed action history,
spec and a fingerprint of native state, exposed observation and last transition.
Restore reconfigures/resets from that seed, replays actions, and verifies the
fingerprint. A mismatch refuses resume. Algorithm global RNG is preserved around
reconstruction. This uses public APIs instead of modifying private task state.

Restoration is O(episode length); action-history checkpoints and per-step snapshot
work also grow with episode length. This path is intended for short CPU research
runs, not high-throughput long-horizon training. spec records
snapshot_strategy=verified_episode_replay. Reconstruction requires compatible
code/runtime/assets and deterministic behavior; custom/nondeterministic tasks may
be refused. There is no blanket cross-hardware bitwise determinism claim.

## Tests

Contract tests use a lightweight double and require no ManiSkill installation.
Opt-in tests use the real Panda PickCube/PhysX environment for state restoration
and the following transition, interrupted off-policy/on-policy loops, metric
rollback, and collect/train/evaluate/completed-stage resume:

```sh
EVO_RUN_MANISKILL=1 python -m pytest tests/experiments --noconftest -o addopts='' -p no:cacheprovider -q
```

The online tests use a counting probe to check transitions and checkpoints, not
a new RL baseline. Full SAC/ACP/VLA training is outside this smoke test. Keep
code/dependencies unchanged during a run; strict resume refuses changed provenance.
See docs/validation/maniskill_20261218 for retained actual evidence.

## Official references

- [Quickstart](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/quickstart.html)
- [CPU Gym wrapper / RL setup](https://maniskill.readthedocs.io/en/latest/user_guide/reinforcement_learning/setup.html)
- [Observation and privileged state](https://maniskill.readthedocs.io/en/latest/user_guide/concepts/observation.html)
- [macOS installation](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/macos_install.html)
- [Native state APIs](https://github.com/mani-skill/ManiSkill/blob/main/mani_skill/envs/sapien_env.py)


For household Fetch tasks, see [ManiSkill-HAB integration](mshab_experiments.md). HAB uses the same Environment protocol and runner.


For task/robot-specific automatic expert selection, see [ManiSkill experts](maniskill_experts.md).
