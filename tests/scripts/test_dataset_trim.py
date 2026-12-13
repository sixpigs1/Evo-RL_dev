from types import SimpleNamespace

from datasets import Dataset

from lerobot.scripts.lerobot_trim_dataset import build_trim_plan


def test_trim_plan_preserves_episode_without_sustained_motion():
    data = SimpleNamespace(
        hf_dataset=Dataset.from_dict({"episode_index": [0] * 8 + [1] * 8 + [2] * 5,
                    "action": [[x] for x in [0, 0, 0, 0, 2, 2, 2, 2] + [0] * 8 + [0, 2, 2, 2, 2]]}),
        meta=SimpleNamespace(total_episodes=3, features={"action": {}}, episodes=[
            {"dataset_from_index": a, "dataset_to_index": b} for a, b in [(0, 8), (8, 16), (16, 21)]
        ]),
        fps=2,
    )
    plan = build_trim_plan(data, motion_threshold=1, min_moving_frames=3, keep_static_seconds=1)
    assert plan["motion_detected"].tolist() == [True, False, True]
    assert plan["trim_frames"].tolist() == [2, 0, 0]
    assert plan["output_frames"].tolist() == [6, 8, 5]


def test_trim_video_and_metadata(tmp_path):
    import numpy as np

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.scripts.lerobot_trim_dataset import rewrite_dataset

    features = {
        "action": {"dtype": "float32", "shape": (1,), "names": ["joint"]},
        "observation.images.cam": {
            "dtype": "video", "shape": (32, 32, 3), "names": ["height", "width", "channels"],
        },
    }
    cameras = ["observation.images.cam", "observation.images.left", "observation.images.right"]
    for camera in cameras[1:]:
        features[camera] = dict(features[cameras[0]])
    root = tmp_path / "source"
    dataset = LeRobotDataset.create("local/source", fps=5, root=root, features=features, vcodec="h264")
    for episode in range(2):
        for frame in range(12):
            dataset.add_frame({
                "action": np.array([episode == 0 and frame >= 8], dtype=np.float32),
                **{camera: np.full((32, 32, 3), frame * 16 + i * 10, dtype=np.uint8)
                   for i, camera in enumerate(cameras)},
                "task": "pick",
            })
        dataset.save_episode(extra_episode_metadata={"episode_success": "success" if episode == 0 else "failure"})
    dataset.finalize()
    dataset = LeRobotDataset("local/source", root=root, video_backend="pyav")
    plan = build_trim_plan(dataset, motion_threshold=0.5, min_moving_frames=2, keep_static_seconds=0.4)
    assert plan.trim_frames.tolist() == [6, 0]
    target = tmp_path / "trimmed"
    rewrite_dataset(dataset, plan=plan, destination=target, output_repo_id="local/trimmed", vcodec="h264",
                    image_writer_threads=1)
    result = LeRobotDataset("local/trimmed", root=target, video_backend="pyav")
    assert len(dataset) == 24 and len(result) == 18
    assert [ep["episode_success"] for ep in result.meta.episodes] == ["success", "failure"]
    for dest_index, source_index in [(0, 6), (5, 11), (6, 12), (17, 23)]:
        output, original = result[dest_index], dataset[source_index]
        np.testing.assert_array_equal(output["action"], original["action"])
        for camera in cameras:
            np.testing.assert_allclose(output[camera], original[camera], atol=0.02)
