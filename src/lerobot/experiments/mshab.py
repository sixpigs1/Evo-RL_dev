"""ManiSkill-HAB task plans connected directly to the shared Environment contract."""

import copy
from pathlib import Path

import numpy as np

from .maniskill import ManiSkillEnvironment, _scalar, _version
from .storage import digest, file_hash

TASKS = {"tidy_house", "prepare_groceries", "set_table"}
SUBTASKS = {"sequential", "pick", "place", "navigate", "open", "close"}
HAB_STATE_KEYS = [
    "agent.qpos",
    "agent.qvel",
    "extra.tcp_pose_wrt_base",
    "extra.obj_pose_wrt_base",
    "extra.goal_pos_wrt_base",
    "extra.is_grasped",
]


class HABEnvironment(ManiSkillEnvironment):
    """Reuse ManiSkill transport/replay; leave physics and task judging to HAB.

    Default observations explicitly include native object/goal state and the
    current skill ID. This is a privileged-state interface smoke configuration,
    not the official depth-policy protocol or a language-conditioned policy.
    """

    def __init__(
        self,
        task="tidy_house",
        *,
        subtask="sequential",
        split="val",
        task_plan_path=None,
        spawn_data_path=None,
        plan_indices=None,
        include_task_progress=True,
        max_episode_steps=None,
        state_keys=None,
        reward_mode=None,
        env_kwargs=None,
        **kwargs,
    ):
        if task not in TASKS or subtask not in SUBTASKS or split not in {"train", "val"}:
            raise ValueError("HAB requires a supported task, subtask and train/val split")
        if type(include_task_progress) is not bool:
            raise ValueError("include_task_progress must be a boolean")
        if plan_indices is not None and (
            not isinstance(plan_indices, list)
            or not plan_indices
            or any(type(i) is not int or i < 0 for i in plan_indices)
            or len(set(plan_indices)) != len(plan_indices)
        ):
            raise ValueError("plan_indices must be a nonempty list of unique nonnegative integers")
        reserved = {"env_id", "robot_uids"} & kwargs.keys()
        env_kwargs = dict(env_kwargs or {})
        reserved |= {"task_plans", "scene_builder_cls", "spawn_data_fp"} & env_kwargs.keys()
        if reserved:
            raise ValueError(f"HAB owns these settings: {sorted(reserved)}")
        if subtask == "sequential" and spawn_data_path is not None:
            raise ValueError("spawn_data_path applies only to HAB subtask training environments")
        # Lazy imports keep the original MuJoCo and plain ManiSkill paths independent.
        try:
            import mani_skill
            import mshab
            import mshab.envs  # noqa: F401
            from mshab.envs.planner import plan_data_from_file
        except ImportError as exc:
            raise ImportError("Install the separate HAB runtime; see docs/mshab_experiments.md") from exc
        asset_dir = Path(mani_skill.ASSET_DIR)
        rearrange = asset_dir / "scene_datasets/replica_cad_dataset/rearrange"
        plan_path = (
            Path(task_plan_path).expanduser()
            if task_plan_path
            else (rearrange / "task_plans" / task / subtask / split / "all.json")
        )
        if not plan_path.is_file():
            raise FileNotFoundError(f"Missing HAB task plan: {plan_path}; see docs/mshab_experiments.md")
        plan_data = plan_data_from_file(str(plan_path))
        expected_scene = (
            "ReplicaCAD" + "".join(word.capitalize() for word in task.split("_")) + split.capitalize()
        )
        if plan_data.dataset != expected_scene:
            raise ValueError(
                f"HAB task/split requires scene builder {expected_scene}, got {plan_data.dataset}"
            )
        if not plan_data.plans:
            raise ValueError("HAB task plan file contains no plans")
        if plan_indices is not None:
            if max(plan_indices) >= len(plan_data.plans):
                raise ValueError("HAB plan_indices exceeds the task plan file")
            plan_data.plans = [plan_data.plans[i] for i in plan_indices]
        if subtask != "sequential" and any(
            len(plan.subtasks) != 1 or plan.subtasks[0].type != subtask for plan in plan_data.plans
        ):
            raise ValueError("HAB training plans must contain one matching subtask per plan")
        spawn_path = None
        if subtask != "sequential":
            spawn_path = (
                Path(spawn_data_path).expanduser()
                if spawn_data_path
                else (rearrange / "spawn_data" / task / subtask / split / "spawn_data.pt")
            )
            if not spawn_path.is_file():
                raise FileNotFoundError(f"Missing HAB spawn states: {spawn_path}")
        if max_episode_steps is None:
            # Match HAB's native per-skill budgets; the environment also judges failure.
            max_episode_steps = max(
                sum(500 if s.type == "navigate" else 200 for s in plan.subtasks) for plan in plan_data.plans
            )
        self._plan_data = plan_data
        self.include_task_progress = include_task_progress
        package_dir = Path(next(iter(mshab.__path__)))
        self._hab_settings = {
            "task": task,
            "subtask": subtask,
            "split": split,
            "task_plan_path": str(plan_path.absolute()),
            "task_plan_sha256": file_hash(plan_path),
            "plan_indices": copy.deepcopy(plan_indices),
            "selected_plan_count": len(plan_data.plans),
            "scene_builder": plan_data.dataset,
            "asset_dir": str(asset_dir.absolute()),
            "spawn_data_path": str(spawn_path.absolute()) if spawn_path else None,
            "spawn_data_sha256": file_hash(spawn_path) if spawn_path else None,
            "include_task_progress": include_task_progress,
            "mshab_version": _version("mshab"),
            "mshab_source_sha256": digest(
                {str(p.relative_to(package_dir)): file_hash(p) for p in sorted(package_dir.rglob("*.py"))}
            ),
        }
        self._spawn_path = spawn_path
        # Single CPU sampling must not silently reserve only the first scene.
        env_kwargs.setdefault("require_build_configs_repeated_equally_across_envs", False)
        env_kwargs.setdefault("randomize_build_configs_per_env", True)
        super().__init__(
            "SequentialTask-v0" if subtask == "sequential" else f"{subtask.capitalize()}SubtaskTrain-v0",
            robot_uids="fetch",
            state_keys=HAB_STATE_KEYS if state_keys is None else state_keys,
            max_episode_steps=max_episode_steps,
            reward_mode=reward_mode or ("sparse" if subtask == "sequential" else "normalized_dense"),
            env_kwargs=env_kwargs,
            **kwargs,
        )
        self._spec["backend"] = "maniskill_hab"
        self._spec["privileged_state_selected"] |= include_task_progress
        self._spec["task_progress_order"] = ["pick", "place", "navigate", "open", "close", "complete"]

    def _make_native_env(self, gym, env_id, **kwargs):
        self.settings["hab"] = copy.deepcopy(self._hab_settings)
        kwargs["task_plans"] = self._plan_data.plans
        kwargs["scene_builder_cls"] = self._plan_data.dataset
        if self._spawn_path:
            kwargs["spawn_data_fp"] = str(self._spawn_path)
        return gym.make(env_id, **kwargs)

    def _observation(self, raw):
        result = super()._observation(raw)
        if self.include_task_progress:
            native = self.env.unwrapped
            pointer = int(_scalar(native.subtask_pointer))
            if pointer < 0 or pointer > len(native.task_plan):
                raise ValueError("Invalid HAB subtask pointer")
            task_id = 5 if pointer == len(native.task_plan) else int(_scalar(native.task_ids[pointer]))
            if task_id not in range(6):
                raise ValueError("Unsupported HAB skill ID")
            result["observation.task"] = np.eye(6, dtype=np.float32)[task_id]
        return result


def make_mshab(parameters):
    return HABEnvironment(**parameters)
