# Algorithm and workflow validation, 2026-12-13

Implementation tested: `4ca8109951e4622dc82b2692fdeb6468c146753c`, clean source checkout.
Platform: native Apple Silicon macOS, Python 3.13.7, MuJoCo 3.4.0, CGL; the overlay environment used for the earlier macOS check. This is not the complete repository-pinned training environment; in particular inherited Torch versions exceed the repository constraints.

## Regression checks

`tests/experiments`, `tests/simulation`, and `tests/envs/test_libero_worker_platform.py`: **96 passed in 52.77s** (27 new experiment cases, 63 existing simulation cases, 6 backend-selection cases). New coverage includes uninterrupted versus interrupted/restored offline/off-policy/on-policy training, metric rollback, completed-stage verification, immutable copied inputs, subprocess timeouts, actor/learner-style readiness/peer failure/cleanup, and symlink-aware checkpoint fingerprints. The raw log is retained here.

Ruff check and format verification passed for all 18 new Python files; `git diff --check` passed. All three workflow JSON examples passed schema/reference validation. Full repository hardware/model tests were not run.

## Native MuJoCo workflow

Configuration: `examples/experiments/mujoco_bc.json`. The archived `run/` contains its actual effective configurations, package/source/asset provenance, dataset, model checkpoint, metrics and summaries. Paths in that original manifest refer to the original run directory; this archive is an evidence copy, not a relocated resumable run.

- SO-101 reach, expert collection seeds 0–2: 3/3 success, 36 transitions.
- Minimal NumPy LinearBC: 100 offline optimizer updates with batches of 16.
- Independent learned-policy evaluation seeds 10000–10002: **0/3 success**, all timed out after 100 steps.
- Running the same CLI again with `--resume` on the unchanged tested commit succeeded. Every stage remained at one attempt, and every completed stage file retained both its SHA-256 and modification time.

A successful workflow means collection/training/evaluation executed and recorded their results; it does not mean the learned policy qualified for a robot trial. This small state-only BC example is an integration reference, not an RL performance baseline. The observations omit privileged target positions. No performance claim or statistical qualification follows from three episodes.

The existing PyAV/OpenCV duplicate Objective-C receiver warning appeared; neither subprocess failed. Full SAC optimization, ACP/VLA training, Linux and Windows execution of this new workflow remain unverified. Service orchestration was tested using real lightweight Python subprocesses, not a full SAC learning job.

The later archive commit adds evidence only. Strict resume compares Git provenance, so use the tested implementation revision and original environment when reproducing its resume result; a newer commit intentionally requires a new run.
