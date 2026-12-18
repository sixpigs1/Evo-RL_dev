# Unified experiments

This layer connects the algorithm contracts in [algorithm_extensions.md](algorithm_extensions.md)
to a versioned, resumable workflow. It supplements the existing training commands;
it does not change their algorithm mathematics or success predicates.

## Run an actual minimal workflow

Prepare the normal MuJoCo dependencies and pinned Menagerie assets. From this
checkout, with its `src` on PYTHONPATH:

```sh
python -m lerobot.experiments --config examples/experiments/mujoco_bc.json --dry-run
python -m lerobot.experiments --config examples/experiments/mujoco_bc.json --run-dir outputs/experiments/my_run
python -m lerobot.experiments --config examples/experiments/mujoco_bc.json --run-dir outputs/experiments/my_run --resume
```

On macOS select `MUJOCO_GL=cgl` when images are requested; on the validated Linux
server use EGL. Set LEROBOT_MENAGERIE_ROOT to the pinned assets when needed.
The smoke example collects privileged expert reach trajectories, trains the
minimal LinearBC reference, and evaluates its checkpoint on seeds 10000–10002.
Its purpose is to exercise the integration, not to claim a strong learned baseline.

For a second simulator, select `lerobot.experiments.maniskill:make_maniskill`.
The [ManiSkill guide](maniskill_experiments.md) covers its upstream API,
single-CPU scope, observation/action semantics and verified episode-replay
checkpoints. `examples/experiments/maniskill_bc.json` runs random collection,
the same LinearBC learner and independent evaluation without changing the runner.

Run directories must not already exist unless `--resume` is specified. A unique
directory is generated under output_root when --run-dir is omitted. Configuration
paths and native local inputs are resolved against the JSON configuration's parent
directory. Explicit --run-dir is resolved against the calling directory. working_dir
defaults to this source checkout and controls legacy subprocess working directories.

## Configuration

Top-level fields are schema_version=1, name, seed, optional output_root/working_dir,
an optional default environment factory/parameters, and an ordered stages array.
Each stage has a unique lowercase id and one kind:

| Kind | Required configuration | Outputs usable by later stages |
| --- | --- | --- |
| collect | Algorithm and environment; optional episodes/max_steps | dataset, summary, metrics |
| train | Algorithm, environment and training budget; dataset for offline mode | checkpoint, summary, metrics |
| evaluate | Algorithm/environment; optional checkpoint; episodes/max_steps/start_seed | summary, metrics |
| command | Importable module; optional inline config, argument array, env, artifacts, timeout_s | log and named artifacts |
| services | Ordered process specifications, a final main process, optional TCP readiness and timeout | Per-process logs and named artifacts |

Stage environment overrides the default environment as a whole. Each native stage
can override the seed. `${seed}`, `${run_dir}`, `${stage_dir}` and
`${stages.earlier_id.output_name}` are resolved without evaluating Python or shell
code. A whole-value reference preserves its JSON type; embedded references become
strings. Forward references, duplicate stage ids and unknown fields are rejected.

Native training.mode selects offline, off_policy or on_policy. Offline budgets use
updates/batch_size; off-policy budgets use steps/batch_size with optional capacity,
learning_starts, warmup_steps and updates_per_step; on-policy uses steps/rollout_steps.
checkpoint_every counts optimizer updates offline and environment steps online.

Datasets can be local NPZ, local LeRobot, or a custom adapter selected by
format=plugin, factory=module:factory, parameters={...}. Custom adapters expose
sample(batch_size, rng) and return canonical batches. Declare their local source
files/directories through stage.inputs so data versions are recorded.
Stateless adapters must use the supplied RNG for sampling; adapters with private
cursors or random state must implement state_dict/load_state_dict for resume.

## Existing collection, value, ACP and evaluation scripts

A command stage uses `[this_python, -m, module, ...args]`, never a shell. Its inline
config is saved in the stage directory and passed with --config_path. Put normal
script settings there, including model-specific camera/action features and ACP
conditions. Use `${stage_dir}` for the script's output_dir/dataset.root and
`${seed}` for its seed. CLI-only settings such as --policy.path belong in args.

For example, choose lerobot.scripts.lerobot_record, lerobot_value_train,
lerobot_value_infer, lerobot_train or lerobot_eval as appropriate. Save the actual
script's configuration schema; this layer does not reinterpret all model-specific
options. The legacy_pipeline example is an editable illustration with explicitly
marked local dataset/checkpoint placeholders, not a pretrained asset download.
It includes independent value training and policy evaluation stages; extend it
with your actual advantage-inference and ACP training settings as needed.

Declare local datasets, initial weights and other inputs in stage.inputs. Contents
are SHA-256 hashed (all files and symlink targets for directories; cycles are rejected). Artifact paths may be
absolute or relative to stage_dir, but declared outputs must stay within run_dir.
A zero subprocess exit code is followed by output existence/integrity checks.

Native collection produces compact NPZ transitions for algorithm development.
Use the existing recording command when LeRobot video/HIL datasets are required.
Existing value/ACP tools expect their LeRobot schema, rather than the native NPZ.

Value inference writes advantage labels into its dataset. To preserve prior data
versions, use command.copy_inputs={"dataset": "${stages.record.dataset}"} and point
that command's dataset root at `${stage_dir}/inputs/dataset`. The source is hashed
and copied before launch; only the new stage's copy is mutated. Declare the final
labeled copy as an artifact. This also avoids invalidating earlier completed stages
when resuming. Copies are explicit because large video datasets can be expensive.

Long-running SAC actor/learner commands can use a services stage. Processes launch
in order; an optional ready={host, port, timeout_s} waits for a service's TCP listener
before the next process starts. An already occupied readiness port is refused.
The final process named by main (normally actor) determines completion; an earlier
peer exit fails the stage. On main completion or failure the supervisor stops its
remaining process groups with a bounded grace period and saves exit codes/logs.
See sac_services.json, derived from the existing CPU example. Required grpc and SAC
dependencies still need to be installed. Actual SAC optimization and checkpointing
remain the existing scripts' responsibility; periodic save_freq determines durable
training state. This adapter is distinct from the native Algorithm plugin API.

## What is saved

manifest.json records run/stage status, attempts, timestamps, effective seeds,
Python/platform, installed distribution versions, Git commit and dirty-source
fingerprints, entrypoint source fingerprints, environment/action specification,
asset/simulator versions where supplied, input fingerprints and output digests.
config.json preserves the workflow; each stage saves effective_config.json.
Dirty tracked code is saved in source.diff; untracked code/config/document sources
are copied into source_snapshot. Environment variables are limited to selected
runtime settings, rather than dumping the full environment. Plugin parameters and
inline command configs are saved verbatim: keep credentials out of configuration.

Native stages write metrics.jsonl and summary.json. Collection creates a transition
NPZ archive. Training creates a checkpoint with algorithm state, loop counters,
sampler/private-context RNG, Python/NumPy RNG and Torch RNG when Torch was loaded.
Online checkpoints additionally save replay/partial rollout, environment snapshot,
current observation and episode counters. Plugins must include their own optimizer,
scheduler, private RNG and recurrent state. MPS-specific RNG state is not captured
by this generic runner; use a plugin-specific implementation before claiming exact
resume of stochastic MPS training.

The snapshots use trusted local pickle payloads with checksums and atomic file
replacement. Never load untrusted downloaded experiment checkpoints. Dependency
versions and code snapshots provide provenance; they are not a container image or
a guarantee of bitwise determinism across hardware/driver versions.

## Resume and failure behavior

- Completed stages are skipped only after verifying their inputs, outputs and
  entrypoint source. Altered completed artifacts are marked invalid and require
  manual inspection or a new run; they are not overwritten.
- Config, code, Python/platform or installed-package changes are refused on resume. Start a new run
  to compare a new algorithm, extend budgets or change parameters.
- Native training resumes from the latest durable checkpoint, rolling metrics
  back to that checkpoint so steps are not duplicated. Work after the last saved
  checkpoint may be repeated. Online resume requires environment snapshots.
- Collection commits complete episodes. An interrupted partial episode is rerun
  from its deterministic starting seed. Evaluation restarts its unfinished stage.
- Interrupted command stages require explicit resume_args or resume_config in the
  original workflow. Supply the existing tool's documented resume/checkpoint
  settings. Without them the runner refuses to rerun a potentially destructive
  training/recording command. It cannot infer optimizer restoration for every tool.
- Interrupted service groups likewise require explicit resume instructions for
  every process. Their startup, peer failure and shutdown are supervised, but the
  framework cannot manufacture missing actor/learner optimizer checkpoints.
- Native failures and Ctrl+C update the manifest; subprocess failures preserve
  command.log and stop later stages. Timeouts terminate the owned process group
  on POSIX, and the direct child on Windows. Windows process-tree behavior and the
  full workflow have not been validated.
- A run lock prevents concurrent writers. A stale same-host lock is removed only
  when its owner PID no longer exists; a different-host lock requires inspection.

No automatic Git pull occurs while an experiment is executing. Pull/merge and
resolve collaborator changes before modifying the code, then keep that code fixed
throughout a run. The development commits for this feature were made after pulls;
Git conflicts must be left for human inspection rather than overwritten.


For household Fetch tasks, see [ManiSkill-HAB integration](mshab_experiments.md). HAB uses the same Environment protocol and runner.


For task/robot-specific automatic expert selection, see [ManiSkill experts](maniskill_experts.md).
