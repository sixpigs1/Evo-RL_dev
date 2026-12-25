# Automatic expert selection and ManiSkill official planners

Linux qualification on 2026-12-25: ten operational experts each completed two
ten-seed runs; the final run's per-task rates are 100%,90%,100%,100%,40%,80%,100%,
90%,100%,80% in the table order below. The two drawing scenes now use a retained
GPU renderer, avoiding reproduced native `none`-backend crashes, but the pinned
upstream PandaStick planner has a constructor signature mismatch. Drawing expert
episodes remain blocked and are explicitly skipped; registration does not imply
qualified execution. See the [full report and evidence](validation/maniskill_linux_20261225/README.md).

Expert stages explicitly use `lerobot.experiments.experts:make_expert`. This
factory selects by **backend + task + robot/tool + control mode**. It never
replaces a learned algorithm or falls back to random actions.

- Existing MuJoCo joint-target environments select the existing ScriptedExpert,
  which already dispatches its task-specific controllers.
- Plain ManiSkill environments select a registered upstream motion-planning
  solution. Eight entries use Panda, PegInsertionSide and PlugCharger use
  Panda WristCam, and DrawTriangle/DrawSVG use Panda Stick. Unknown tasks, wrong robots, delta-position control, other
  backends and GPU batches fail explicitly.
- HAB and LIBERO experts are not enabled by this factory. This change does not
  extend the HAB integration.

List the ManiSkill combinations without loading MPlib:

```sh
PYTHONPATH=src python -m lerobot.experiments.experts
```

## Coverage

| Task | Robot |
| --- | --- |
| PickCube-v1 | panda |
| PushCube-v1 | panda |
| StackCube-v1 | panda |
| PlaceSphere-v1 | panda |
| PegInsertionSide-v1 | panda_wristcam |
| PlugCharger-v1 | panda_wristcam |
| PullCube-v1 | panda |
| PullCubeTool-v1 | panda |
| LiftPegUpright-v1 | panda |
| StackPyramid-v1 | panda |
| DrawTriangle-v1 | panda_stick |
| DrawSVG-v1 | panda_stick |

These are registered adapters for the twelve solvers in the pinned upstream
Panda-family registry. Registration and a completed rollout do not establish
success on every seed. Check the actual success counts, exceptions and horizons
in the retained validation report before choosing a test suite.

## Pinned task construction compatibility

The pinned upstream PegInsertionSide and PlugCharger tasks support
`panda_wristcam`; using `panda` triggers a compatibility warning and can skip
robot-specific initialization. Both the expert registry and suite now select
the declared robot, and the adapter rejects unsupported native task/robot pairs
before construction.

Several pinned task builders omit construction poses even though their episode
reset later assigns poses. The adapter uses local task subclasses to provide
separated construction poses for PlaceSphere's sphere/bin, PullCube's target,
and PullCubeTool's cube/tool. PullCubeTool, StackPyramid, and drawing robots get
an explicit tabletop base pose (DrawTriangle already supplies one upstream).
These fixes do not modify the installed package,
global registries, reset sampling, task geometry, reward or success predicates.
Existing upstream poses are preserved; the temporary actor-builder factory is
restored after construction, including on errors. The patch is version-gated
and recorded as `initial_pose_compatibility` in the environment specification.

Real equivalence tests compare seeded native states, observations and the next
transition against the unpatched task with the correct robot, and check that
construction warnings disappear. See `test_maniskill_initial_poses.py`.

For actual multi-seed qualification, the isolated-process launcher records every
task's exit status, success counts and failed seeds. It does not replace failed
seeds or count explicitly skipped tasks as passes:

```sh
PYTHONPATH=src python examples/experiments/validate_maniskill_experts.py \
  --episodes 10 --output outputs/validation/maniskill-experts-10
```

If a drawing task crashes, `probe_maniskill_drawing.py` reproduces scene creation
using only native ManiSkill/Gym, without Evo-RL or MPlib. It tests both tasks,
single/two live environments and two forced reconfigurations per instance.
Each case is a child process, and its logs and return code are preserved. An
upstream-native blocker must be documented before using explicit `--skip` and
`--skip-reason`; skipped tasks have zero tested episodes, never a success rate.

Drawing uses `render_backend=gpu` even for state observations: both upstream
tasks create hundreds of visual materials during scene construction. Native
Linux renderer comparisons succeeded with two live GPU-renderer scenes and
forced reconfiguration. The adapter's default `auto` therefore retains the GPU
renderer for these two tasks, while other state tasks retain `none`. Explicitly
requesting `none` for drawing fails before native scene creation. This changes
render-resource configuration only: physics stays `physx_cpu`, observations stay
state-only, and no viewer or camera capture is requested. Installed SAPIEN,
ManiSkill, Vulkan drivers, dot counts, geometry and success thresholds are not
modified.

Drawing horizons now use the upstream defaults: 300 steps for DrawTriangle and
500 for DrawSVG. Their preallocated ink budgets are 300 and 1000 dots. The old
1500/5000 smoke caps could index beyond those buffers on unsuccessful episodes;
the adapter now rejects a horizon exceeding the actual task's ink budget before
native construction. It does not enlarge the buffers or relax the task.

## Why the adapter does more than rename an expert

The official solver calls reset/step internally and generates a whole trajectory.
Our Algorithm interface returns one action while the shared loop owns step.
Calling the solver inside act on the actual environment would advance physics
and lose transitions from the buffer.

MotionPlanningExpert therefore runs the unchanged upstream solver in a private
single-CPU environment configured identically to the actual environment. Its
reset uses the actual episode seed and the global RNG state captured before
that reset. The adapter records executed actions and fingerprints of native
physics, selected observations and transition results. The actual shared loop
then executes one action per step and verifies each expected state. Divergence
is an error; it never silently replays stale controls. The last actual result is
also verified when saving the expert state.

This costs one additional CPU rollout and temporary environment per episode,
plus action/fingerprint storage. It is a correctness-first reference and data
collector, not a batched GPU planning backend. Python/NumPy/Torch RNG state is
preserved around oracle generation. MPlib 0.1.1 does not expose a global planner
seed API (recorded as planner_seed_api=false), so independently regenerated
OMPL paths are not promised bitwise identical. The concrete generated controls
are saved and their actual replay is verified.

The oracle stops at the same native termination or TimeLimit as the actual env.
If a solver returns early, the adapter holds its last target until the episode
ends. A normal `-1` planning failure is labelled planner_failed and never converted
to success; unexpected solver errors propagate. No failing seeds are silently
skipped or replaced. Native success/termination/reward remain authoritative.

## Controls, data and privileged information

All registered experts require **pd_joint_pos**, the absolute-position mode used
by the official data-generation entry point. There is no unverified conversion
to pd_joint_delta_pos. The environment's native bounds remain authoritative and
its executed controls are stored in the dataset.

Experts use internal object/goal geometry for planning and are explicitly marked
privileged in the recorded expert selection. Learned policy observations remain
controlled by state_keys/cameras. The PickCube BC sample explicitly selects
proprioception, object/goal/EE state and grasp information; it is a privileged
state example, not a vision-only benchmark. The tiny LinearBC model checks the
training path and is not guaranteed to solve the task.

Manifests record the selected backend/task/robot/control/solver, MPlib version and
upstream motion-planning Python source hash. Each episode summary also records
planning status, planning seed, planned controls and actual executed count.
Existing NPZ datasets, metrics, checkpoint and completed-stage resume mechanisms
are reused. No new experiment kind, physics engine or training loop is introduced.

## Runtime and macOS

The pinned ManiSkill nightly 2026.8.2.400 requires **mplib==0.1.1 on Linux**;
installing the newer 0.2.1 simultaneously causes a dependency conflict. Use
SAPIEN 3.0.3, NumPy 1.26.4, and CPU Torch 2.7.1/torchvision 0.22.1 for the
isolated expert runtime. svgpathtools is needed by DrawSVG.

MPlib provides Linux/x86_64 wheels. The native Mac simulator can still run ordinary
policies, but it does not thereby acquire these official experts. This integration
does not replace the planner with a different IK method or an unmerged fallback
that omits obstacle handling. Use an x86_64 Ubuntu machine with a supported
rendering device for the actual experts. Container emulation is not a
representative throughput benchmark. Even state-only SAPIEN scenes create
rendering materials and need a supported
Vulkan device. Docker Desktop on this Mac did not provide one: installing Mesa
lavapipe exposed a CPU Vulkan device, but SAPIEN still refused scene creation.
The Mac container is therefore a dependency check, not a qualified expert runtime.

A minimal Linux runtime can install the versions above and use this checkout on
PYTHONPATH. A complete compatible project runtime may install `.[maniskill-experts]`.
The optional extra includes a Linux/x86_64 marker for MPlib; native Mac users get
an actionable error if they select it without a working planner.

```sh
docker build --platform linux/amd64 \
  -f examples/experiments/Dockerfile.maniskill-experts \
  -t evo-maniskill-experts:20261218 examples/experiments
```

On a Linux NVIDIA host with a working Vulkan driver and NVIDIA Container Toolkit,
mount the checkout read-only and put managed outputs on a separate writable
mount. CPU physics still uses the graphics device for scene materials. This
command is prepared for later Ubuntu validation, not claimed tested on this Mac:

```sh
mkdir -p outputs/maniskill-experts
docker run --rm --platform linux/amd64 --gpus all \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
  -v "$PWD:/workspace:ro" -v "$PWD/outputs/maniskill-experts:/results" \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  evo-maniskill-experts:20261218 \
  python -m lerobot.experiments \
  --config examples/experiments/maniskill_expert_bc.json --run-dir /results/pickcube
```

If the checkout is a Git worktree, its .git file points outside that mount. Mount
the common Git directory at its referenced path as well when Git provenance is
required. Avoid treating a run with unavailable Git metadata as source-qualified
benchmark evidence. The main-folder report separates completed local checks
from the deferred Ubuntu validation.

## Experiments and validation

- maniskill_expert_bc.json: three expert demonstrations, three independent
  expert-reference episodes, offline BC and independent learned-policy evaluation.
- maniskill_expert_suite.json: all twelve registered tasks, three fixed seeds
  each. The first six are the suggested basic test suite. StackPyramid has an
  explicitly longer smoke horizon; drawing uses native defaults. These are not official benchmark
  comparison settings. Failed task success remains a failed reference episode.
- mujoco_bc.json now uses the same automatic expert factory. The old explicit
  ScriptedExpert factory remains available for existing configurations.
- maniskill_bc.json retains the previous short random-action interface smoke.

```sh
python -m pytest tests/experiments/test_experts.py --noconftest -o addopts='' -p no:cacheprovider -q
EVO_RUN_MANISKILL_EXPERTS=1 python -m pytest tests/experiments/test_experts_integration.py \
  --noconftest -o addopts='' -p no:cacheprovider -q
```

Use the same code/runtime/config for --resume. Changes to selection, action
semantics, packages or source are not a reason to ignore strict provenance checks.
Start a fresh run instead. See retained validation evidence for actual outcomes.

## Upstream references

- [Official task-to-solver registry](https://github.com/mani-skill/ManiSkill/blob/main/mani_skill/examples/motionplanning/panda/run.py)
- [Motion planning guide](https://maniskill.readthedocs.io/en/latest/user_guide/data_collection/motionplanning.html)
- [MPlib supported platform](https://github.com/haosulab/MPlib)

## Current validation boundary

The official experts have not passed real task-success tests on this Mac. Local
contract tests verify selection, controls, RNG handling, snapshots and failure
reporting. The optional test_expert_transport.py uses actual Mac SAPIEN physics
with an explicitly labelled planner double to check adapter transport across
all twelve environments; it does not exercise the official planning algorithms.
Official MPlib/solver tests remain opt-in for a supported Ubuntu runtime.

This factory is for fresh expert collection/reference episodes. Mid-episode HIL
takeover is not implemented by the precomputed-episode adapter.

Local validation on 2026-12-18: 102 cases passed, 19 were intentionally skipped
(six HAB physical cases and thirteen official ManiSkill expert cases). The twelve
Mac physics transport cases use an explicitly marked planner double. Linux
container contract tests passed 85 cases with 36 physical cases skipped, and
all twelve actual upstream solver functions imported with matching signatures.
Automatic MuJoCo expert collection remained 3/3 successful. Actual ManiSkill
expert task success is deferred to Ubuntu by user choice.

An interrupted, uncommitted expert episode may regenerate a different stochastic
OMPL path on resume because MPlib0.1.1 exposes no global planner RNG checkpoint.
No exact stochastic-planner continuation claim is made. See
[local evidence](validation/maniskill_experts_20261218/README.md).
