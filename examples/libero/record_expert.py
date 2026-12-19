"""Collect a LIBERO expert episode and its replay inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
from robosuite.utils.transform_utils import quat2axisangle

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.envs.libero import LiberoEnv, _get_suite
from lerobot.envs.libero_expert import MOTION_PROFILES, SUPPORTED_SUITES, LiberoExpert


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=SUPPORTED_SUITES)
    parser.add_argument("task_id", type=int)
    parser.add_argument("init_state_index", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--motion-seed", type=int, help="Vary the arm start, approach and transfer paths")
    parser.add_argument("--sample-layout", action="store_true", help="Use the positional index as a layout seed")
    parser.add_argument("--motion-profile", choices=MOTION_PROFILES, default="arc")
    args = parser.parse_args()
    if args.motion_profile != "arc" and args.motion_seed is None:
        parser.error("--motion-profile requires --motion-seed")
    index = None if args.sample_layout else args.init_state_index
    env = LiberoEnv(
        _get_suite(args.suite), args.task_id, args.suite,
        obs_type="pixels_agent_pos", autoreset=False, init_states=not args.sample_layout,
    )
    try:
        obs, _ = env.reset(
            seed=args.init_state_index,
            options={"init_state_index": index, "motion_seed": args.motion_seed},
        )
        expert = LiberoExpert(env, motion_profile=args.motion_profile)
        frames = []
        states = [env._env.get_sim_state()]
        while True:
            action = expert.action()
            robot = obs["robot_state"]
            state = np.r_[robot["eef"]["pos"], quat2axisangle(robot["eef"]["quat"].copy()),
                          robot["gripper"]["qpos"]].astype(np.float32)
            if frames and np.linalg.norm(state[3:6] - frames[-1]["observation.state"][3:6]) > np.pi:
                raise ValueError("Discontinuous end-effector orientation in demonstration")
            frames.append({
                "observation.images.image": obs["pixels"]["image"][::-1, ::-1].copy(),
                "observation.images.image2": obs["pixels"]["image2"][::-1, ::-1].copy(),
                "observation.state": state, "action": action,
                "complementary_info.collector_policy_id": "scripted_expert",
                "complementary_info.expert_stage": expert.stage,
                "task": env.task_description,
            })
            obs, _, terminated, truncated, info = env.step(action)
            states.append(env._env.get_sim_state())
            if terminated or truncated or expert.failure:
                break
        args.output.mkdir(parents=True, exist_ok=False)
        features = {
            key: {"dtype": "video", "shape": frames[0][key].shape,
                  "names": ["height", "width", "channels"]}
            for key in ("observation.images.image", "observation.images.image2")
        }
        features.update({
            "observation.state": {"dtype": "float32", "shape": (8,), "names": None},
            "action": {"dtype": "float32", "shape": (7,), "names": None},
            "complementary_info.collector_policy_id": {"dtype": "string", "shape": (1,), "names": None},
            "complementary_info.expert_stage": {"dtype": "string", "shape": (1,), "names": None},
        })
        ds = LeRobotDataset.create(
            "local/libero_expert", 20, features, root=args.output / "dataset",
            robot_type="panda", vcodec="h264",
        )
        try:
            for frame in frames:
                ds.add_frame(frame)
            ds.save_episode(parallel_encoding=False, extra_episode_metadata={
                "episode_success": "success" if info["is_success"] else "failure",
            })
        finally:
            ds.finalize()
        np.savez_compressed(args.output / "trace.npz", states=np.stack(states),
                            actions=np.stack([frame["action"] for frame in frames]))
        (args.output / "trace.json").write_text(json.dumps({
            "suite": args.suite, "task_id": args.task_id, "init_state_index": index,
            "motion_seed": args.motion_seed, "motion_profile": args.motion_profile,
            "orientation": "robosuite.quat2axisangle",
            "seed": args.init_state_index, "steps": len(frames), "success": bool(info["is_success"]),
            "reason": info.get("termination_reason", expert.failure),
        }, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
