"""Opt-in checks with the real SAPIEN/PhysX task, not the contract-test double."""

import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest

from lerobot.experiments import Algorithm, AlgorithmMode, PolicyAction
from lerobot.experiments.maniskill import ManiSkillEnvironment
from lerobot.experiments.runner import run_experiment
from lerobot.experiments.storage import artifact, load_checkpoint

pytestmark = pytest.mark.skipif(
    os.environ.get("EVO_RUN_MANISKILL") != "1", reason="Set EVO_RUN_MANISKILL=1 in the ManiSkill runtime"
)


class LoopProbe(Algorithm):
    """Exercise real online transitions and update/checkpoint plumbing, not an RL baseline."""

    def __init__(self, context):
        super().__init__(context)
        self.mode = AlgorithmMode(context.parameters["mode"])
        self.calls, self.history = 0, []

    def act(self, observation, *, deterministic):
        self.calls += 1
        marker = Path(self.context.parameters["marker"])
        if self.calls == 5 and not marker.exists():
            marker.touch()
            raise KeyboardInterrupt("real-physics checkpoint interruption")
        return PolicyAction(np.full(self.context.environment_spec["action_shape"], 0.01, np.float32))

    def update(self, batch):
        self.history.append(copy.deepcopy(batch))
        return {"probe_updates": len(self.history)}

    def state_dict(self):
        return {"calls": self.calls, "history": copy.deepcopy(self.history)}

    def load_state_dict(self, state):
        self.calls, self.history = state["calls"], copy.deepcopy(state["history"])


def test_real_snapshot_replay_and_following_transition():
    env = ManiSkillEnvironment(max_episode_steps=8)
    try:
        observation, _ = env.reset(seed=4)
        assert set(observation) == {"observation.state"}
        assert env.spec["action_shape"] == [8]
        assert env.spec["privileged_state_selected"] is False
        action = env.sample_action(np.random.default_rng(12))
        env.step(action)
        saved = env.state_dict()
        expected = env.step(action)
        env.load_state_dict(saved)
        actual = env.step(action)
        for key in expected[0]:
            np.testing.assert_array_equal(actual[0][key], expected[0][key])
        assert actual[1:4] == expected[1:4]
    finally:
        env.close()


def test_real_rgb_policy_observation_boundary():
    env = ManiSkillEnvironment(
        obs_mode="rgb",
        render_backend="sapien_cpu",
        max_episode_steps=2,
        env_kwargs={"sensor_configs": {"width": 64, "height": 64}},
    )
    try:
        observation, _ = env.reset(seed=4)
        cameras = [key for key in observation if key.startswith("observation.images.")]
        assert cameras
        assert set(observation) == {"observation.state", *cameras}
        for key in cameras:
            assert observation[key].shape == (64, 64, 3)
            assert observation[key].dtype == np.uint8
        assert env.spec["privileged_state_selected"] is False
        env.step(np.zeros(env.spec["action_shape"], np.float32))
    finally:
        env.close()


@pytest.mark.parametrize("mode", ["off_policy", "on_policy"])
def test_real_online_interruption_resume(tmp_path, mode):
    marker = tmp_path / "interrupted"
    config = {
        "schema_version": 1,
        "name": "real_maniskill_loop",
        "seed": 3,
        "working_dir": str(tmp_path),
        "environment": {
            "factory": "lerobot.experiments.maniskill:make_maniskill",
            "parameters": {"max_episode_steps": 4},
        },
        "stages": [
            {
                "id": "train",
                "kind": "train",
                "checkpoint_every": 3,
                "algorithm": {
                    "factory": __name__ + ":LoopProbe",
                    "parameters": {"mode": mode, "marker": str(marker)},
                },
                "training": {
                    "mode": mode,
                    "steps": 9,
                    **({"batch_size": 2} if mode == "off_policy" else {"rollout_steps": 4}),
                },
            }
        ],
    }
    marker.touch()
    full = run_experiment(config, config_path=tmp_path / "workflow.json", run_dir=tmp_path / "full")
    marker.unlink()
    with pytest.raises(KeyboardInterrupt):
        run_experiment(config, config_path=tmp_path / "workflow.json", run_dir=tmp_path / "resumed")
    resumed = run_experiment(
        config, config_path=tmp_path / "workflow.json", run_dir=tmp_path / "resumed", resume=True
    )
    first = load_checkpoint(full["stages"]["train"]["outputs"]["checkpoint"])
    second = load_checkpoint(resumed["stages"]["train"]["outputs"]["checkpoint"])
    assert first["loop_state"]["interactions"] == second["loop_state"]["interactions"] == 9
    assert len(first["algorithm_state"]["history"]) == len(second["algorithm_state"]["history"])
    for a, b in zip(first["algorithm_state"]["history"], second["algorithm_state"]["history"], strict=True):
        for key in ("actions", "rewards", "terminated", "truncated"):
            np.testing.assert_array_equal(a[key], b[key])
        for key in a["observations"]:
            np.testing.assert_array_equal(a["observations"][key], b["observations"][key])
    second_path = resumed["stages"]["train"]["outputs"]["metrics"]
    rows = [json.loads(line) for line in Path(second_path).read_text().splitlines()]
    assert [row["interactions"] for row in rows] == list(range(1, 10)), second_path


def test_real_collect_train_eval_workflow_and_completed_resume(tmp_path):
    root = Path(__file__).resolve().parents[2]
    path = root / "examples/experiments/maniskill_bc.json"
    config = json.loads(path.read_text())
    config["working_dir"] = str(root)
    run_dir = tmp_path / "pipeline"
    manifest = run_experiment(config, config_path=path, run_dir=run_dir)
    assert manifest["status"] == "succeeded"
    stages = manifest["stages"]
    with np.load(stages["collect"]["outputs"]["dataset"], allow_pickle=False) as data:
        assert data["action"].shape == (16, 8)
    metrics_path = Path(stages["train"]["outputs"]["metrics"])
    assert len(metrics_path.read_text().splitlines()) == 20
    evaluation = json.loads(Path(stages["evaluate"]["outputs"]["summary"]).read_text())
    assert [row["seed"] for row in evaluation["per_episode"]] == [10000, 10001]
    before = {
        str(p): (artifact(p), p.stat().st_mtime_ns) for p in (run_dir / "stages").rglob("*") if p.is_file()
    }
    manifest = run_experiment(config, config_path=path, run_dir=run_dir, resume=True)
    after = {
        str(p): (artifact(p), p.stat().st_mtime_ns) for p in (run_dir / "stages").rglob("*") if p.is_file()
    }
    assert before == after
    assert all(stage["attempts"] == 1 for stage in manifest["stages"].values())
