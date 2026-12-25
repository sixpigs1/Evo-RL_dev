"""Narrow construction fixes for the pinned ManiSkill task implementations.

Use per-instance task subclasses and builder factories. Do not patch upstream
files, global registries, rewards, reset randomization, or renderer resources.
"""

import copy
import importlib.metadata
import weakref

INITIAL_POSE_REVISION = "maniskill-2026.8.2.400-initial-poses-v1"
_ACTOR_TASKS = {"PlaceSphere-v1", "PullCube-v1", "PullCubeTool-v1"}
_AGENT_TASKS = {"PullCubeTool-v1", "StackPyramid-v1", "DrawSVG-v1"}


def _actor_poses(env, task):
    # Construction poses separate collision shapes before the first reset. The
    # upstream _initialize_episode still selects every actual episode pose.
    if task == "PlaceSphere-v1":
        return {
            "sphere": ((-0.15, 0, env.radius), None),
            "bin": ((0.15, 0, env.short_side_half_size), None),
        }
    if task == "PullCube-v1":
        return {"goal_region": ((-0.2, 0, 0.001), (2**-0.5, 0, 2**-0.5, 0))}
    if task == "PullCubeTool-v1":
        return {
            "cube": ((0.3, 0.3, env.cube_half_size), None),
            "l_shape_tool": ((-0.3, -0.3, env.height / 2), None),
        }
    return {}


def _task_class(original, task):
    import sapien

    methods = {"__module__": __name__}
    if task in _AGENT_TASKS:

        def load_agent(self, options):
            return original._load_agent(self, options, initial_agent_poses=sapien.Pose([-0.615, 0, 0]))

        methods["_load_agent"] = load_agent
    if task in _ACTOR_TASKS:

        def load_scene(self, options):
            scene = self.scene
            original_create = scene.create_actor_builder
            missing = object()
            previous = vars(scene).get("create_actor_builder", missing)
            poses = _actor_poses(self, task)

            def create_builder(*args, **kwargs):
                builder = original_create(*args, **kwargs)
                reference = weakref.ref(builder)
                original_build = builder.build.__func__

                def build(*args, **kwargs):
                    builder = reference()
                    name = kwargs.get("name", args[0] if args else None)
                    if builder.initial_pose is None and name in poses:
                        position, quaternion = poses[name]
                        builder.initial_pose = sapien.Pose(
                            p=position, **({"q": quaternion} if quaternion is not None else {})
                        )
                    try:
                        return original_build(builder, *args, **kwargs)
                    finally:
                        del builder.build

                builder.build = build
                return builder

            scene.create_actor_builder = create_builder
            try:
                return original._load_scene(self, options)
            finally:
                if previous is missing:
                    del scene.create_actor_builder
                else:
                    scene.create_actor_builder = previous

        methods["_load_scene"] = load_scene
    return type(f"InitialPose{original.__name__}", (original,), methods)


def make_compatible_env(gym, env_id, **kwargs):
    from mani_skill.utils.registration import REGISTERED_ENVS

    registered = REGISTERED_ENVS[env_id]
    original = registered.cls
    supported = original.SUPPORTED_ROBOTS
    # The two pinned drawing tasks annotate a literal list without assigning it.
    if supported is None:
        annotation = original.__dict__.get("__annotations__", {}).get("SUPPORTED_ROBOTS")
        if isinstance(annotation, (list, tuple)):
            supported = annotation
    robot = kwargs.get("robot_uids")
    if supported is not None and robot is not None and robot not in supported:
        raise ValueError(f"{env_id} does not support robot_uids={robot!r}; supported: {supported}")
    if env_id in {"DrawTriangle-v1", "DrawSVG-v1"}:
        limit = kwargs.get("max_episode_steps", gym.spec(env_id).max_episode_steps)
        if limit is None or limit < 1 or limit > original.MAX_DOTS:
            raise ValueError(
                f"{env_id} max_episode_steps must be within its ink budget 1..{original.MAX_DOTS}"
            )

    if env_id not in _ACTOR_TASKS | _AGENT_TASKS:
        return gym.make(env_id, **kwargs)
    version = importlib.metadata.version("mani_skill-nightly")
    if version != "2026.8.2.400":
        raise ValueError(f"Review initial-pose compatibility for ManiSkill version {version}")
    # Copy specifications so asset checks, default kwargs, and ManiSkill's native
    # TimeLimit wrapper remain intact. Neither public registry is mutated.
    local_registration = copy.copy(registered)
    local_registration.cls = _task_class(original, env_id)
    spec = copy.deepcopy(gym.spec(env_id))
    spec.entry_point = local_registration.make
    return gym.make(spec, **kwargs)
