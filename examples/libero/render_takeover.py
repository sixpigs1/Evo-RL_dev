"""Render a pair of takeover benchmark traces with both RGB views."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from lerobot.envs.libero import LiberoEnv, _get_suite


def render(env, seed, actions, trigger, name):
    obs, _ = env.reset(seed=seed, options={"init_state_index": seed})
    frames = []
    for frame_no in range(len(actions) + 1):
        views = obs["pixels"]
        rgb = np.hstack([views[key][::-1, ::-1] for key in ("image", "image2")])
        frame = Image.new("RGB", (rgb.shape[1], rgb.shape[0] + 28), "#14212b")
        frame.paste(Image.fromarray(rgb), (0, 28))
        phase = "FAULT PREFIX" if frame_no < trigger else name
        elapsed = frame_no / 20
        ImageDraw.Draw(frame).text((8, 8), f"{phase} | {elapsed:.2f}s | fork at {trigger/20:.2f}s", fill="white")
        frames.append(frame.tobytes())
        if frame_no < len(actions):
            obs, _, terminated, truncated, info = env.step(actions[frame_no])
            if (terminated or truncated) and frame_no != len(actions)-1:
                raise RuntimeError("Replay terminated before the recorded end")
    return frames, bool(info["is_success"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with np.load(args.trace, allow_pickle=False) as trace:
        row = json.loads(str(trace["metadata"]))
        env = LiberoEnv(_get_suite(row["suite"]), row["task_id"], row["suite"], autoreset=False)
        try:
            clips = []
            for name, label in (("control", "WITHOUT TAKEOVER"), ("expert", "EXPERT TAKEOVER")):
                frames, success = render(env, row["seed"], trace[name], row["trigger_frame"], label)
                if success != row[f"{name}_success"]:
                    raise RuntimeError(f"{name} replay success differs from result")
                clips.append(frames)
        finally:
            env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".part.mp4")
    try:
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-s", "512x568", "-r", "20", "-i", "pipe:0",
                   "-an", "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(temporary)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for index in range(max(map(len, clips)) + 15):
                for frames in clips:
                    encoder.stdin.write(frames[min(index, len(frames)-1)])
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("ffmpeg failed")
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
