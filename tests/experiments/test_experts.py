"""Expert selection and imperative-solver adaptation without MPlib or SAPIEN."""

import copy
import sys
import types

import numpy as np
import pytest

from lerobot.experiments import AlgorithmContext, experts
from lerobot.experiments.storage import digest, rng_state


def spec(task="PickCube-v1", robot="panda", control="pd_joint_pos"):
    return {
        "backend": "maniskill",
        "settings": {
            "env_id": task,
            "robot_uids": robot,
            "control_mode": control,
            "sim_backend": "physx_cpu",
            "num_envs": 1,
        },
    }


@pytest.mark.parametrize("task,entry", list(experts.MANISKILL_SOLUTIONS.items()))
def test_selects_all_twelve_official_solutions(task, entry):
    robot, module = entry
    selected = experts.select_expert(spec(task, robot))
    assert selected["solver"].endswith("." + module + ":solve")
    assert selected["robot"] == robot and selected["privileged"]


@pytest.mark.parametrize(
    "value",
    [
        {"backend": "maniskill_hab"},
        {"backend": "libero"},
        {"backend": "real_robot"},
        spec("Unknown-v1"),
        spec(robot="so101"),
        spec("DrawSVG-v1", "panda"),
        spec("PegInsertionSide-v1", "panda"),
        spec("PlugCharger-v1", "panda"),
        spec(control="pd_joint_delta_pos"),
        {"backend": "mujoco", "action_semantics": "velocity"},
    ],
)
def test_unsupported_combinations_are_not_substituted(value):
    with pytest.raises(ValueError):
        experts.select_expert(value)


def test_existing_mujoco_spec_selects_existing_expert():
    s = {
        "mujoco": "3.4.0",
        "menagerie": "pinned",
        "robot": {"task": "reach", "embodiment": "so101"},
        "action_semantics": "absolute_joint_targets",
    }
    assert experts.select_expert(s)["solver"] == "lerobot.simulation.expert:ScriptedExpert"


class PlanningEnv:
    created = []

    def __init__(self, **settings):
        self.settings = settings or spec()["settings"]
        self.env = types.SimpleNamespace(unwrapped=types.SimpleNamespace(agent=None))
        self.closed = False
        self.created.append(self)
        self.reset(seed=0)

    @property
    def spec(self):
        return spec()

    def reset(self, *, seed):
        self._reset_rng = rng_state()
        self._seed, self._actions, self._done = seed, [], False
        self.value = float(seed)
        self.last = None
        return {"observation.state": np.array([self.value], np.float32)}, {}

    def step(self, action):
        if self._done:
            raise RuntimeError("finished")
        action = np.clip(np.asarray(action, np.float32), -1, 1)
        self.value += float(action.sum())
        self._actions.append(action.copy())
        self._done = len(self._actions) == 4
        self.last = (self.value, self._done)
        return (
            {"observation.state": np.array([self.value], np.float32)},
            self.value,
            self._done,
            False,
            {"executed_action": action},
        )

    def _current_fingerprint(self):
        return digest([self.value, self.last])

    def close(self):
        self.closed = True


@pytest.fixture
def planner(monkeypatch):
    PlanningEnv.created = []

    def solve(env, *, seed, debug, vis):
        env.reset(seed=seed)
        assert not debug and not vis
        env.step(np.array([0.1, 0.2], np.float32))
        env.step(np.array([-0.2, 0.3], np.float32))
        return None

    monkeypatch.setattr(experts, "ManiSkillEnvironment", PlanningEnv)
    monkeypatch.setattr(experts, "_load_solver", lambda selection: (solve, {"test_source": "fixed"}))
    monkeypatch.setitem(sys.modules, "mplib", types.SimpleNamespace(set_global_seed=lambda seed: None))
    env = PlanningEnv()
    env.reset(seed=7)
    context = AlgorithmContext(0, {}, env.spec, np.random.default_rng(0), env)
    return experts.make_expert(context), env


def test_planning_does_not_step_real_env_and_preserves_global_rng(planner):
    expert, env = planner
    before = np.random.get_state()
    action = expert.act({}, deterministic=True).action
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    assert not env._actions and env._seed == 7
    assert PlanningEnv.created[-1].closed
    env.step(action)
    for _ in range(3):
        env.step(expert.act({}, deterministic=True).action)
    assert env._done and expert.expert_diagnostics["executed_steps"] == 4
    expert.state_dict()  # verifies the final actual result, not merely the last pre-step state
    with pytest.raises(RuntimeError, match="exhausted"):
        expert.act({}, deterministic=True)


def test_actual_state_divergence_is_refused(planner):
    expert, env = planner
    env.step(expert.act({}, deterministic=True).action)
    env.value += 1
    with pytest.raises(ValueError, match="diverged"):
        expert.act({}, deterministic=True)


def test_snapshots_restore_action_cursor_and_verify_selection(planner):
    expert, env = planner
    env.step(expert.act({}, deterministic=True).action)
    state = expert.state_dict()
    expected = expert.act({}, deterministic=True).action
    expert.load_state_dict(state)
    np.testing.assert_array_equal(expert.act({}, deterministic=True).action, expected)
    altered = copy.deepcopy(state)
    altered["selection"]["robot"] = "another"
    with pytest.raises(ValueError, match="changed"):
        expert.load_state_dict(altered)


def test_failed_plan_is_labelled_and_does_not_fake_success(planner):
    expert, env = planner
    original = expert.solve

    def fail(*args, **kwargs):
        original(*args, **kwargs)
        return -1

    expert.solve = fail
    env.step(expert.act({}, deterministic=True).action)
    assert expert.expert_diagnostics["planning_status"] == "planner_failed"
    assert not env._done


def test_solver_error_closes_private_environment(planner):
    expert, _ = planner

    def broken(*args, **kwargs):
        raise RuntimeError("upstream problem")

    expert.solve = broken
    with pytest.raises(RuntimeError, match="upstream problem"):
        expert.act({}, deterministic=True)
    assert PlanningEnv.created[-1].closed


def test_missing_mplib_has_actionable_error(monkeypatch):
    monkeypatch.setattr(experts.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match="Linux/x86_64"):
        experts._load_solver(experts.select_expert(spec()))


def test_registry_matches_pinned_upstream_task_list():
    import ast
    import importlib.util
    from pathlib import Path

    package = importlib.util.find_spec("mani_skill")
    if package is None:
        pytest.skip("ManiSkill is optional")
    source = Path(package.origin).parent / "examples/motionplanning/panda/run.py"
    tree = ast.parse(source.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "MP_SOLUTIONS" for t in node.targets
        ):
            assert {ast.literal_eval(k) for k in node.value.keys} == set(experts.MANISKILL_SOLUTIONS)
            break
    else:
        pytest.fail("Upstream expert registry was not found")
