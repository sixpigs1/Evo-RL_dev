# ManiSkill-HAB validation, 2026-12-18

Source under test: clean commit `5eaf9c63b570b97eff352c960b8b9f1b811e72b3`.
Upstream HAB: `e9ff3d23496d38e4431c8d913e147ffa007f7f72`.
Host: Apple M1 Mac; Python 3.11.17, ManiSkill nightly 2026.8.2.400,
SAPIEN 3.0.3, Torch 2.7.1. Physics is CPU, rendering uses the existing
Vulkan/MoltenVK runtime. Plain ManiSkill and MuJoCo CLI checks used their
unchanged separate runtimes; their manifests list actual packages.

- experiments-pytest.log: all 68 experiment cases passed, including six real
  HAB tests and five existing real ManiSkill tests. Source behavior matched
  5eaf9c6; only the final validation prose was appended before that commit.
- contracts-pytest.log: 57 passed; eleven opt-in physical checks intentionally
  skipped in the dependency-light run, then enabled in the full run above.
- hab_run: official TidyHouse val plan 0; four random transitions, four BC
  updates, independent-seed evaluation 0/1. This checks interfaces, not learning
  performance or official benchmark compliance.
- maniskill_run: unchanged PickCube sample; sixteen transitions, twenty updates,
  independent evaluation 0/2.
- mujoco_run: unchanged SO-101 Reach sample; expert 3/3 and 36 transitions,
  100 BC updates, independent learned-policy evaluation 0/3.
- Each verification JSON checks completed-stage hashes and modification times
  before/after --resume, with attempt counts remaining one.
- resource-manifest.json identifies 1,304 source asset files, approximately
  402 MB, their hashes and official sources. This is a smoke subset, not full
  train/val benchmark coverage. It includes official Pick spawn states but no
  demonstrations or all-scene navigation-distance arrays.

Raw logs, manifests, configs, datasets and checkpoints are retained as evidence.
Absolute artifact paths in manifests refer to the original temporary test runs;
these copies are not runnable relocated checkpoints. Source provenance uses the
original Git commit and is intentionally strict. This archive commit advances
HEAD; create a fresh run at the current revision rather than resuming these
runs after changing code. See docs/mshab_experiments.md for current commands.

During setup, the MS_ASSET_DIR/data resource layout and test fixture visibility
were corrected. MuJoCo CLI initially omitted the existing
LEROBOT_MENAGERIE_ROOT environment variable; restoring it passed without any
MuJoCo code change. The final evidence above records successful runs.
