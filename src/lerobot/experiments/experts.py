"""Select task/robot-specific experts without changing the shared rollout loop."""

import copy
import importlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path

import numpy as np

from .api import Algorithm, AlgorithmMode, PolicyAction
from .maniskill import ManiSkillEnvironment
from .storage import digest, file_hash, restore_rng, rng_state, seed_all

# These are the twelve upstream Panda-family solutions, not a promise of success
# on every seed. Drawing uses a different robot/tool and a different action shape.
MANISKILL_SOLUTIONS = {
    "PickCube-v1": ("panda", "pick_cube"),
    "PushCube-v1": ("panda", "push_cube"),
    "StackCube-v1": ("panda", "stack_cube"),
    "PlaceSphere-v1": ("panda", "place_sphere"),
    "PegInsertionSide-v1": ("panda_wristcam", "peg_insertion_side"),
    "PlugCharger-v1": ("panda_wristcam", "plug_charger"),
    "PullCube-v1": ("panda", "pull_cube"),
    "PullCubeTool-v1": ("panda", "pull_cube_tool"),
    "LiftPegUpright-v1": ("panda", "lift_peg_upright"),
    "StackPyramid-v1": ("panda", "stack_pyramid"),
    "DrawTriangle-v1": ("panda_stick", "draw_triangle"),
    "DrawSVG-v1": ("panda_stick", "draw_svg"),
}


def select_expert(spec):
    """Pure compatibility check: never guess another robot or substitute randomness."""
    backend = spec.get("backend")
    if backend is None and spec.get("mujoco") and spec.get("menagerie"):
        backend = "mujoco"  # Existing adapter specifications predate the backend field.
    if backend == "mujoco":
        if spec.get("action_semantics") not in {
            "absolute_joint_targets",
            "normalized_absolute_joint_targets",
        }:
            raise ValueError("MuJoCo expert requires the existing joint-target interface")
        robot = spec["robot"]
        return {
            "backend": backend,
            "task": robot["task"],
            "robot": robot["embodiment"],
            "control_mode": spec["action_semantics"],
            "solver": "lerobot.simulation.expert:ScriptedExpert",
            "privileged": True,
        }
    if backend != "maniskill":
        raise ValueError(f"No automatic expert for backend {backend!r}; HAB/LIBERO are not enabled here")
    settings = spec["settings"]
    task, robot = settings["env_id"], settings["robot_uids"]
    if task not in MANISKILL_SOLUTIONS:
        raise ValueError(f"No official expert registered for ManiSkill task {task!r}")
    expected_robot, module = MANISKILL_SOLUTIONS[task]
    if robot != expected_robot:
        raise ValueError(f"{task} expert requires robot_uids={expected_robot!r}, received {robot!r}")
    if settings["control_mode"] != "pd_joint_pos":
        raise ValueError(
            "Official ManiSkill experts require control_mode=pd_joint_pos; no implicit action conversion"
        )
    if settings["sim_backend"] != "physx_cpu" or settings["num_envs"] != 1:
        raise ValueError("Official expert adapter requires one PhysX CPU environment")
    return {
        "backend": backend,
        "task": task,
        "robot": robot,
        "control_mode": "pd_joint_pos",
        "solver": f"mani_skill.examples.motionplanning.panda.solutions.{module}:solve",
        "privileged": True,
        "execution": "verified_seeded_episode_plan",
    }


def _load_solver(selection):
    if importlib.util.find_spec("mplib") is None:
        raise ImportError(
            "Official ManiSkill experts need MPlib (Linux/x86_64). "
            "Use the isolated Linux expert runtime in docs/maniskill_experts.md; "
            "the Mac simulator alone does not install this planner."
        )
    import mani_skill

    module, name = selection["solver"].split(":")
    source = Path(mani_skill.__file__).parent / "examples/motionplanning"
    metadata = {
        "mplib_version": importlib.metadata.version("mplib"),
        "planner_seed_api": callable(getattr(importlib.import_module("mplib"), "set_global_seed", None)),
        "solution_source_sha256": digest(
            {str(p.relative_to(source)): file_hash(p) for p in sorted(source.rglob("*.py"))}
        ),
    }
    return getattr(importlib.import_module(module), name), metadata


class _EpisodeFinished(BaseException):
    """Exit an imperative upstream solver exactly at native termination/TimeLimit."""


class _RecordingEpisode:
    def __init__(self, environment, seed, initial_fingerprint, reset_rng):
        self.environment, self.seed = environment, seed
        self.initial_fingerprint = initial_fingerprint
        self.reset_rng = copy.deepcopy(reset_rng)
        self.actions, self.fingerprints, self.resets = [], [], 0
        self.result = None

    @property
    def unwrapped(self):
        return self.environment.env.unwrapped

    def reset(self, *, seed=None, **kwargs):
        if self.resets or seed != self.seed or kwargs:
            raise ValueError("Official expert attempted an unexpected episode reset")
        restore_rng(self.reset_rng)
        result = self.environment.reset(seed=seed)
        self.resets += 1
        if self.environment._current_fingerprint() != self.initial_fingerprint:
            raise ValueError("Expert planning environment differs from the actual seeded reset")
        return result

    def step(self, action):
        self.fingerprints.append(self.environment._current_fingerprint())
        self.result = self.environment.step(action)
        self.actions.append(self.result[4]["executed_action"].copy())
        if self.result[2] or self.result[3]:
            raise _EpisodeFinished
        return self.result


class MotionPlanningExpert(Algorithm):
    """Run an upstream imperative solver in a matching private CPU environment.

    The actual loop still owns every real step. The oracle records a bounded
    episode, then act() checks native state/observation/result fingerprints and
    returns one recorded action at a time. No threads, double-stepping, hidden
    resets of the real environment, or unverifiable action-mode conversion.
    This intentionally trades extra CPU simulation/memory for a small adapter.
    """

    mode = AlgorithmMode.INFERENCE

    def __init__(self, context):
        super().__init__(context)
        if type(context.environment) is not ManiSkillEnvironment:
            raise TypeError("MotionPlanningExpert requires the plain ManiSkillEnvironment adapter")
        self.expert_selection = select_expert(context.environment_spec)
        self.solve, metadata = _load_solver(self.expert_selection)
        self.expert_selection.update(metadata)
        self.reset()

    def reset(self):
        self.actions, self.fingerprints, self.cursor = [], [], 0
        self.final_fingerprint = None
        self.status, self.seed = "not_planned", None

    @property
    def expert_diagnostics(self):
        return {
            "planning_status": self.status,
            "episode_seed": self.seed,
            "planned_steps": len(self.actions),
            "executed_steps": self.cursor,
        }

    def _plan(self):
        actual = self.context.environment
        if actual._done or actual._actions:
            raise ValueError("Reset ManiSkill before starting an expert episode")
        self.seed = actual._seed
        before_rng = rng_state()
        oracle = None
        try:
            seed_all(self.seed)
            mplib = importlib.import_module("mplib")
            set_seed = getattr(mplib, "set_global_seed", None)
            if set_seed is not None:
                set_seed(self.seed)
            oracle = ManiSkillEnvironment(**copy.deepcopy(actual.settings))
            episode = _RecordingEpisode(oracle, self.seed, actual._current_fingerprint(), actual._reset_rng)
            try:
                result = self.solve(episode, seed=self.seed, debug=False, vis=False)
                self.status = (
                    "planner_failed"
                    if isinstance(result, (int, np.integer)) and result == -1
                    else "completed"
                )
                if not episode.resets:
                    raise ValueError("Official expert did not reset its planning episode")
                # Solvers may finish before success/rest or TimeLimit. Hold their
                # last target; never reset, skip a failed seed, or fake success.
                if episode.actions:
                    hold = episode.actions[-1]
                else:
                    qpos = oracle.env.unwrapped.agent.robot.get_qpos()
                    qpos = qpos.detach().cpu().numpy().reshape(-1)
                    hold = (
                        qpos[:7] if self.expert_selection["robot"] == "panda_stick" else np.r_[qpos[:7], 1.0]
                    )
                while True:
                    episode.step(hold)
            except _EpisodeFinished:
                if self.status == "not_planned":
                    self.status = "native_terminal"
            self.actions, self.fingerprints = episode.actions, episode.fingerprints
            self.final_fingerprint = oracle._current_fingerprint()
        finally:
            if oracle is not None:
                oracle.close()
            restore_rng(before_rng)

    def _verify_cursor(self):
        expected = (
            self.fingerprints[self.cursor] if self.cursor < len(self.actions) else self.final_fingerprint
        )
        if self.context.environment._current_fingerprint() != expected:
            raise ValueError(
                "Expert trajectory diverged from actual environment; refusing to replay stale actions"
            )

    def act(self, observation, *, deterministic):
        if self.status == "not_planned":
            self._plan()
        self._verify_cursor()
        if self.cursor >= len(self.actions):
            raise RuntimeError("Expert episode exhausted; reset the environment and expert")
        action = self.actions[self.cursor].copy()
        self.cursor += 1
        return PolicyAction(action, {"expert_planning_status": self.status})

    def update(self, batch):
        raise TypeError("MotionPlanningExpert is an inference-only privileged reference")

    def state_dict(self):
        if self.actions:
            self._verify_cursor()
        return copy.deepcopy(
            {
                "selection": self.expert_selection,
                "actions": self.actions,
                "fingerprints": self.fingerprints,
                "cursor": self.cursor,
                "final_fingerprint": self.final_fingerprint,
                "status": self.status,
                "seed": self.seed,
            }
        )

    def load_state_dict(self, state):
        if state["selection"] != self.expert_selection:
            raise ValueError("Expert task, robot, control mode or source changed")
        state = copy.deepcopy(state)
        self.actions, self.fingerprints, self.cursor = (
            state["actions"],
            state["fingerprints"],
            state["cursor"],
        )
        self.final_fingerprint, self.status, self.seed = (
            state["final_fingerprint"],
            state["status"],
            state["seed"],
        )


def make_expert(context):
    """Opt-in auto selection for expert/reference stages, never for learned policies."""
    if context.parameters:
        raise ValueError("Automatic expert has no parameters; configure the environment explicitly")
    selection = select_expert(context.environment_spec)
    if selection["backend"] == "maniskill":
        return MotionPlanningExpert(context)
    from .algorithms import ScriptedExpert
    from .environments import MujocoEnvironment

    if not isinstance(context.environment, MujocoEnvironment):
        raise TypeError("MuJoCo expert requires MujocoEnvironment, not another simulator or hardware")
    expert = ScriptedExpert(context)
    expert.expert_selection = selection
    return expert


if __name__ == "__main__":
    print(
        json.dumps(
            {
                task: {"robot": robot, "control_mode": "pd_joint_pos", "module": module}
                for task, (robot, module) in MANISKILL_SOLUTIONS.items()
            },
            indent=2,
        )
    )
