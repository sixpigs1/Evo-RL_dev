# ManiSkill integration validation — 2026-12-18

Implementation tested: `dfd2a79e9c4156d948d24fc11198e3b9646cf775`, clean source.
Pre-change checkpoint: `checkpoint/pre-maniskill-20261218` at `cdab65b`.

## Coverage

- Experiment suite: **48 passed in 19.38s**, including 27 prior cases, 16 new dependency-free contract cases and 5 real SAPIEN/PhysX cases. Real cases cover state reconstruction plus the next transition, RGB proprioception/camera boundary, both online modes' interrupted/resumed transitions and metrics, and random collection → LinearBC fitting → independent evaluation → completed-stage resume.
- Original MuJoCo simulation and platform suite: **69 passed in 44.79s** in the previous isolated MuJoCo environment. These are separate test cases, giving **117 unique passing cases**.
- Ruff check and format verification passed; git diff --check passed. All four JSON examples validated. pip check in the ManiSkill runtime reported no broken requirements.

Contract doubles are not represented as real simulation coverage. The five integration cases used native Panda PickCube-v1, PhysX CPU and the actual CPUGymWrapper. The online counting algorithm checks protocol and checkpoint behavior; it is not a production RL baseline.

## Runtime and dependencies

Native Apple Silicon macOS. ManiSkill runtime: Python 3.11.17, mani-skill-nightly 2026.8.2.400, SAPIEN 3.0.3, Torch 2.7.1, torchvision 0.22.1, Gymnasium 1.4.0, NumPy 2.4.6. Full installed versions are in each run manifest.

The Mac runtime required MoltenVK 1.4.2 and Vulkan Loader 1.4.363.0. Upstream forces sapien_cpu rendering on Mac even when render_backend=none is requested; the recorded effective backend captures this. The driver logged Apple M1 / Metal. No full Vulkan SDK or shell-startup modifications were needed. Optional Pinocchio absence and upstream NumPy deprecation warnings did not fail tests. No Cartesian-IK or motion-planning capability is claimed by this joint-control test.

The original MuJoCo runtime remains separate and inherits Torch versions above the repository's constraints, as documented in its earlier validation. No ManiSkill import/dependency was required for its original workflow.

## Clean-commit CLI results

Both workflows were run through `python -m lerobot.experiments` on the clean implementation commit, then repeated with --resume. Every stage remained at one attempt. All completed stage files retained their SHA-256 and nanosecond mtime.

| Workflow | Collection | Training | Independent evaluation |
| --- | --- | --- | --- |
| ManiSkill PickCube/Panda | 2 random episodes, 16 transitions, 8D native controls, 18D default proprioception | LinearBC, 20 updates | Seeds 10000–10001, 0/2 success, 8-step horizons |
| MuJoCo SO-101 reach | 3 expert episodes, 36 transitions, 3/3 success | LinearBC, 100 updates | Seeds 10000–10002, 0/3 success, 100-step horizons |

These are workflow/compatibility checks. Random-action BC is not a qualified control policy. Preserving dense rewards and recording failed evaluations is expected behavior; workflow success does not mean task success.

## Archive and limits

`maniskill_run/` and `mujoco_run/` preserve actual config, manifest, dataset, model, metrics, summaries and effective stage settings. Original manifests contain original absolute paths: these directories are evidence copies, not relocated resumable runs. `verification.json` records the programmatic checks; pytest and CLI logs are retained alongside it.

This later evidence commit changes Git provenance without changing implementation code. Resume intentionally requires unchanged provenance: use the tested implementation revision/original runtime to reproduce that exact resume, or start a new run on a later commit.

Only single-CPU ManiSkill is integrated. GPU batching, all other robots/tasks, full SAC/ACP/VLA learning and real hardware were not validated. Episode-replay snapshots are linear in episode length and conditional on deterministic task/runtime behavior; mismatches refuse restoration. External downloaded assets need explicit input hashing. Existing MuJoCo/LIBERO scene and control code was not modified.
