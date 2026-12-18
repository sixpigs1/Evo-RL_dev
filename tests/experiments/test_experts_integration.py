"""Actual Linux MPlib/SAPIEN checks, opt-in because native Mac has no MPlib."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from lerobot.experiments import AlgorithmContext
from lerobot.experiments.experts import MANISKILL_SOLUTIONS, make_expert
from lerobot.experiments.maniskill import ManiSkillEnvironment
from lerobot.experiments.runner import run_experiment
from lerobot.experiments.storage import artifact

pytestmark = pytest.mark.skipif(
    os.environ.get("EVO_RUN_MANISKILL_EXPERTS") != "1", reason="Requires the documented Linux expert runtime"
)

HORIZONS = {"DrawSVG-v1": 5000, "DrawTriangle-v1": 1500, "StackPyramid-v1": 1200}


@pytest.mark.parametrize("task", list(MANISKILL_SOLUTIONS))
def test_real_official_expert_round_trip(task):
    robot, _ = MANISKILL_SOLUTIONS[task]
    env = ManiSkillEnvironment(
        env_id=task,
        robot_uids=robot,
        control_mode="pd_joint_pos",
        reward_mode="sparse",
        max_episode_steps=HORIZONS.get(task, 500),
    )
    expert = None
    try:
        obs, _ = env.reset(seed=0)
        ctx = AlgorithmContext(0, {}, env.spec, np.random.default_rng(0), env)
        expert = make_expert(ctx)
        n = 0
        while True:
            action = expert.act(obs, deterministic=True).action
            assert action.shape == tuple(env.spec["action_shape"])
            obs, reward, terminated, truncated, info = env.step(action)
            assert np.isfinite(reward)
            n += 1
            if terminated or truncated:
                break
        saved = expert.state_dict()  # also verifies the last real transition
        assert saved["cursor"] == n and saved["final_fingerprint"] == env._current_fingerprint()
        assert expert.expert_selection["task"] == task
        if task == "PickCube-v1":
            assert info["is_success"]
    finally:
        if expert is not None:
            expert.close()
        env.close()


def test_real_expert_collect_train_evaluate_and_completed_resume(tmp_path):
    root = Path(__file__).resolve().parents[2]
    path = root / "examples/experiments/maniskill_expert_bc.json"
    config = json.loads(path.read_text())
    config["working_dir"] = str(root)
    config["stages"][0]["episodes"] = 1
    config["stages"][1]["episodes"] = 1
    config["stages"][2]["training"]["updates"] = 4
    config["stages"][3]["episodes"] = 1
    run = tmp_path / "workflow"
    m = run_experiment(config, config_path=path, run_dir=run)
    assert m["status"] == "succeeded"
    assert m["stages"]["collect"]["expert_selection"]["task"] == "PickCube-v1"
    summary = json.loads(Path(m["stages"]["collect"]["outputs"]["summary"]).read_text())
    assert summary["successes"] == 1 and summary["per_episode"][0]["expert"]["executed_steps"] > 0
    with np.load(m["stages"]["collect"]["outputs"]["dataset"], allow_pickle=False) as data:
        assert data["action"].shape[1] == 8
    before = {str(p): (artifact(p), p.stat().st_mtime_ns) for p in (run / "stages").rglob("*") if p.is_file()}
    resumed = run_experiment(config, config_path=path, run_dir=run, resume=True)
    after = {str(p): (artifact(p), p.stat().st_mtime_ns) for p in (run / "stages").rglob("*") if p.is_file()}
    assert before == after and all(s["attempts"] == 1 for s in resumed["stages"].values())
