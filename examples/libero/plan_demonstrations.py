"""Plan demonstrations with CPU previews. Never write videos or training frames."""

import argparse
import json
from pathlib import Path

import numpy as np
from robosuite.utils.transform_utils import quat2axisangle
from scipy.spatial.transform import Rotation

from lerobot.envs.libero import LiberoEnv, _get_suite
from lerobot.envs.libero_expert import MOTION_PROFILES, SUPPORTED_SUITES, LiberoExpert


def preview(env, seed, motion_seed, profile):
    obs, _ = env.reset(seed=seed, options={"motion_seed": motion_seed})
    initial = env._env.get_sim_state().copy()
    expert = LiberoExpert(env, motion_profile=profile)
    positions, rotations, speeds = [], [], []
    while True:
        robot = obs["robot_state"]["eef"]
        positions.append(robot["pos"].copy())
        rotations.append(quat2axisangle(robot["quat"].copy()))
        action = expert.action()
        speeds.append(np.linalg.norm(action[:3]))
        obs, _, done, truncated, info = env.step(action)
        if done or truncated or expert.failure:
            break
    if not info["is_success"] or len(speeds) <= 30:
        return initial, None, expert.stage
    if np.any(np.linalg.norm(np.diff(rotations, axis=0), axis=1) > np.pi):
        return initial, None, expert.stage

    grid = np.rint(np.linspace(0, len(speeds) - 1, 41)).astype(int)
    xyz = np.stack(positions)
    return initial, {
        "length": len(speeds),
        "xyz": xyz[[0, 10, 30]],
        "path": xyz[grid],
        "rot": Rotation.from_rotvec(np.stack(rotations)[grid]).as_quat(),
        "speed": np.asarray(speeds)[grid],
    }, expert.stage


def metrics(rows):
    def spread(key):
        return np.linalg.norm(np.std([row[key] for row in rows], axis=0), axis=-1) * 1000

    quats = np.stack([row["rot"] for row in rows])
    i, j = np.triu_indices(len(rows), 1)
    dots = np.abs(np.sum(quats[i] * quats[j], axis=-1))
    angles = 2 * np.arccos(np.clip(dots, 0, 1))
    return np.array([
        *spread("xyz"), spread("path").mean(), np.rad2deg(angles.mean()),
        np.std([row["speed"] for row in rows], axis=0).mean(),
        np.std([row["length"] for row in rows]),
    ])



def select(candidates, target):
    # Keep every solvable seed. Prefer routes that clear the weakest metric.
    valid = [[item for item in options if item[1] is not None] for options in candidates]
    selected = [options[0] for options in valid if options]
    if len(selected) < 2:
        raise ValueError("Not enough valid rollouts for a diversity estimate")

    def score(group):
        ratio = np.asarray(metrics([row for _, row in group])) / target
        return (min(1.05, ratio.min()), np.minimum(ratio, 1.05).sum(), -sum(k != "arc" for k, _ in group))

    best = score(selected)
    if best[0] < 1.0:
        # Coordinate search from all feasible single-profile starts.
        for name in sorted({name for options in valid for name, _ in options}):
            choices = [options for options in valid if options]
            trial = [next((x for x in options if x[0] == name), options[0]) for options in choices]
            for _ in range(3):
                for i, options in enumerate(choices):
                    trial[i] = max(options, key=lambda x: score(trial[:i] + [x] + trial[i+1:]))
                if score(trial) > best:
                    selected = trial.copy()
                    best = score(selected)
    return selected


def plan(args, env):
    reference = json.loads(args.reference.read_text())[args.suite]
    target = np.array(reference[env.task_description])
    if target.shape != (7,) or not np.all(np.isfinite(target) & (target > 0)):
        raise ValueError("Expected seven positive diversity targets")
    starts = {}
    candidates = [[] for _ in range(args.count)]
    attempts = []
    selected = []
    measured = None
    for profile in args.profiles:
        for index, options in enumerate(candidates):
            seed = args.start + index
            initial, data, stage = preview(env, seed, seed + args.offset, profile)
            if not np.allclose(starts.setdefault(seed, initial), initial, atol=1e-10, rtol=0):
                raise RuntimeError(f"Layout changed for seed {seed}")
            attempts.append(dict(seed=seed, profile=profile, stage=stage, success=data is not None))
            options.append((profile, data))
        valid = [index for index, group in enumerate(candidates) if any(row is not None for _, row in group)]
        if len(valid) < 2:
            continue
        chosen = select(candidates, target)
        measured = metrics([row for _, row in chosen])
        selected = [
            dict(seed=args.start + index, motion_seed=args.start + index + args.offset, profile=profile)
            for index, (profile, _) in zip(valid, chosen, strict=True)
        ]
        if len(valid) == args.count and np.all(measured >= target):
            break
    return dict(
        suite=args.suite, task=args.task_id, instruction=env.task_description,
        target=target.tolist(), measured=None if measured is None else measured.tolist(),
        attempts=attempts, selected=selected,
        ready=len(selected) == args.count and bool(np.all(measured >= target)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUPPORTED_SUITES)
    parser.add_argument("task_id", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--offset", type=int, default=123457)
    parser.add_argument("--profiles", nargs="+", choices=MOTION_PROFILES, default=MOTION_PROFILES)
    parser.add_argument("--reference", type=Path, default=Path(__file__).with_name("reference_diversity.json"))
    args = parser.parse_args()
    if args.count < 2 or args.start < 0 or args.start + args.offset < 0 or args.output.exists():
        parser.error("Use nonnegative seeds, at least two starts and a new output file")
    env = LiberoEnv(
        _get_suite(args.suite), args.task_id, args.suite, init_states=False,
        camera_obs=False, autoreset=False, obs_type="pixels_agent_pos",
    )
    try:
        result = plan(args, env)
    finally:
        env.close()
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
    if not result["ready"]:
        raise SystemExit("Insufficient successes or diversity. Inspect the saved diagnostics.")


if __name__ == "__main__":
    main()
