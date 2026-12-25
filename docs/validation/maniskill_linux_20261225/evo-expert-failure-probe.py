"""Diagnostic repeats never replace the original ten-seed statistics."""

import json
import resource
import sys
from pathlib import Path

import numpy as np

from lerobot.experiments import AlgorithmContext
from lerobot.experiments.experts import make_expert
from lerobot.experiments.maniskill import ManiSkillEnvironment
from lerobot.experiments.storage import seed_all


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    if isinstance(x, (np.ndarray, np.generic)):
        return x.tolist()
    return x


resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
repo = Path.cwd()
suite = json.loads((repo / "examples/experiments/maniskill_expert_suite.json").read_text())
results = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=False)
reports = []
for row in results:
    failures = row.get("failures", [])
    if not failures:
        continue
    stage = next(s for s in suite["stages"] if s["id"] == row["stage"])
    selected = failures[:2] if row["stage"] == "peginsertionside" else failures[:1]
    for failure in selected:
        seed = failure["seed"]
        print(f"DIAGNOSTIC {row['task']} seed={seed}", flush=True)
        seed_all(0)
        env = expert = None
        actions = []
        try:
            env = ManiSkillEnvironment(**stage["environment"]["parameters"])
            obs, _ = env.reset(seed=seed)
            initial = env._current_fingerprint()
            expert = make_expert(AlgorithmContext(0, {}, env.spec, np.random.default_rng(0), env))
            while True:
                action = expert.act(obs, deterministic=True).action
                obs, reward, terminated, truncated, info = env.step(action)
                actions.append(info["executed_action"])
                if terminated or truncated:
                    break
            saved = expert.state_dict()
            native = env.env.unwrapped
            objects = {}
            for name in ["obj", "cube", "cubeA", "cubeB", "cubeC", "peg", "charger"]:
                actor = getattr(native, name, None)
                if actor is None:
                    continue
                objects[name] = {"pose": plain(actor.pose.raw_pose), "linear_velocity": plain(actor.linear_velocity),
                                 "angular_velocity": plain(actor.angular_velocity),
                                 "grasped": plain(native.agent.is_grasping(actor))}
            detail = {
                "task": row["task"], "seed": seed, "diagnostic_repeat": True,
                "does_not_replace_original_statistics": True,
                "original_success": failure["success"], "success": info["is_success"],
                "initial_fingerprint": initial, "final_fingerprint_verified": saved["final_fingerprint"] == env._current_fingerprint(),
                "expert": expert.expert_diagnostics, "evaluation": plain(native.evaluate()), "objects": objects,
            }
            if hasattr(native, "box_hole_radii"):
                detail["hole_radius"] = plain(native.box_hole_radii)
            if hasattr(native, "peg_half_sizes"):
                detail["peg_half_sizes"] = plain(native.peg_half_sizes)
            reports.append(detail)
            np.savez_compressed(out / f"{row['stage']}-seed{seed}-actions.npz", action=np.asarray(actions))
            (out / "results.json").write_text(json.dumps(reports, indent=2) + "\n")
            print(json.dumps(detail), flush=True)
        finally:
            if expert is not None:
                expert.close()
            if env is not None:
                env.close()
