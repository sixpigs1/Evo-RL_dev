"""Predict open-loop action chunks from recorded LeRobot observations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.utils import prepare_observation_for_inference
from lerobot.utils.constants import ACTION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--checkpoint", action="append", required=True, help="Repeat to compare checkpoints.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vlm-model-name")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.num_samples < 1 or args.horizon < 1:
        parser.error("Sample count and horizon must be positive.")

    dataset = LeRobotDataset(
        f"local/{args.dataset_root.name}", root=args.dataset_root, video_backend="pyav"
    )
    if len(dataset) == 0:
        raise ValueError("The evaluation dataset contains no frames.")
    table = dataset.hf_dataset
    indices = np.sort(
        np.random.default_rng(args.seed).choice(len(dataset), min(args.num_samples, len(dataset)), replace=False)
    )
    action_names = dataset.features[ACTION]["names"]
    episodes = np.asarray(table["episode_index"])
    frames = np.asarray(table["frame_index"])
    actions = np.asarray(table[ACTION], dtype=np.float32).reshape(len(episodes), -1)
    positions = indices[:, None] + np.arange(args.horizon)
    in_range = positions < len(actions)
    positions = np.minimum(positions, len(actions) - 1)
    valid = in_range & (episodes[positions] == episodes[indices, None])
    arrays = {"truth": actions[positions], "valid": valid}
    device = torch.device(args.device)

    for model_index, checkpoint in enumerate(args.checkpoint):
        overrides = [f"--device={device}"]
        if args.vlm_model_name:
            overrides.append(f"--vlm_model_name={args.vlm_model_name}")
        config = PreTrainedConfig.from_pretrained(checkpoint, cli_overrides=overrides)
        policy = get_policy_class(config.type).from_pretrained(checkpoint, config=config, strict=True)
        pre, post = make_pre_post_processors(
            config, pretrained_path=checkpoint, preprocessor_overrides={"device_processor": {"device": str(device)}}
        )
        predicted = []
        with torch.inference_mode():
            for index in indices:
                sample = dataset[int(index)]
                raw = {}
                for name in config.input_features:
                    value = sample[name]
                    if ".images." in name:
                        value = value.mul(255).round().byte().permute(1, 2, 0)
                    raw[name] = value.numpy()
                policy.reset()
                pre.reset()
                post.reset()
                torch.manual_seed(args.seed + int(index))
                observation = prepare_observation_for_inference(raw, device, sample["task"], dataset.meta.robot_type)
                chunk = policy.predict_action_chunk(pre(observation))
                if chunk.ndim != 3 or chunk.shape[0] != 1 or chunk.shape[1] < args.horizon:
                    raise ValueError(f"Checkpoint did not produce the requested horizon: shape {tuple(chunk.shape)}")
                predicted.append(post(chunk[0, : args.horizon]).float().cpu().numpy())
        values = np.stack(predicted)
        if values.shape != arrays["truth"].shape or not np.isfinite(values).all():
            raise ValueError(f"Invalid prediction for {checkpoint}: shape {values.shape}.")
        arrays[f"checkpoint_{model_index}"] = values
        del policy, pre, post, chunk

    args.output_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output_dir / "predictions.npz", **arrays)
    summary = {
        "config": {"action_names": action_names, "checkpoints": args.checkpoint},
        "samples": [
            {"episode_index": int(episodes[i]), "frame_index": int(frames[i]), "index": int(i)}
            for i in indices
        ],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
