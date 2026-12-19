"""Read back a recorded expert episode and verify its physics replay."""

import argparse
import json
from pathlib import Path

import numpy as np
from robosuite.utils.transform_utils import quat2axisangle

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.envs.libero import LiberoEnv, _get_suite


def verify_episode(root, tolerance):
    metadata = json.loads((root / "trace.json").read_text())
    with np.load(root / "trace.npz", allow_pickle=False) as trace:
        states, actions = trace["states"], trace["actions"]
    dataset = LeRobotDataset("local/libero_expert", root=root / "dataset")
    if len(dataset) != metadata["steps"] or len(actions) != len(dataset) or len(states) != len(actions) + 1:
        raise ValueError(f"Episode length mismatch in {root}")
    expected_label = "success" if metadata["success"] else "failure"
    if dataset.meta.episodes[0]["episode_success"] != expected_label:
        raise ValueError(f"Episode label mismatch in {root}")
    orientations = []
    for index in range(len(dataset)):
        row = dataset[index]
        orientations.append(np.asarray(row["observation.state"])[3:6])
        np.testing.assert_array_equal(row["action"], actions[index])
        for camera in ("image", "image2"):
            if row[f"observation.images.{camera}"].shape != (3, 256, 256):
                raise ValueError(f"Unexpected {camera} frame shape at index {index}")

    suite = metadata["suite"]
    env = LiberoEnv(
        _get_suite(suite), metadata["task_id"], suite, autoreset=False, camera_obs="orientation" in metadata,
        obs_type="pixels_agent_pos", init_states=metadata["init_state_index"] is not None,
    )
    try:
        obs, _ = env.reset(
            seed=metadata["seed"],
            options={"init_state_index": metadata["init_state_index"], "motion_seed": metadata.get("motion_seed")},
        )
        # A seeded reset also restores the solver history. Reapplying the
        # flattened state can disturb that history even when qpos and qvel match.
        if not np.array_equal(env._env.get_sim_state(), states[0]):
            obs = env._format_raw_obs(env._env.set_init_state(states[0]))
        max_error = 0.0
        for action, state, orientation in zip(actions, states[1:], orientations, strict=True):
            if metadata.get("orientation") == "robosuite.quat2axisangle":
                expected = quat2axisangle(obs["robot_state"]["eef"]["quat"].copy())
                np.testing.assert_allclose(orientation, expected, atol=1e-6)
            obs, _, _, _, info = env.step(action)
            max_error = max(max_error, float(np.max(np.abs(state - env._env.get_sim_state()))))
        if max_error > tolerance or bool(info["is_success"]) != metadata["success"]:
            raise RuntimeError(f"Replay differs in {root}: maximum state error {max_error}, final {info}")
        return {"path": str(root), "steps": len(actions), "max_state_error": max_error}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("episodes", type=Path, nargs="+")
    parser.add_argument("--tolerance", type=float, default=1e-9)
    args = parser.parse_args()
    for episode in args.episodes:
        print(json.dumps(verify_episode(episode, args.tolerance)), flush=True)


if __name__ == "__main__":
    main()
