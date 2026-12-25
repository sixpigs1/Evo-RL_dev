"""Construction patches must remain local and preserve the native task reset."""

import sys
import types

import pytest

from lerobot.experiments.maniskill_compat import _task_class, make_compatible_env


@pytest.fixture
def task(monkeypatch):
    class Pose:
        def __init__(self, p, q=None):
            self.p, self.q = p, q

    monkeypatch.setitem(sys.modules, "sapien", types.SimpleNamespace(Pose=Pose))

    class Builder:
        def __init__(self):
            self.initial_pose = None

        def build(self, name):
            return name, self.initial_pose

    class Scene:
        def create_actor_builder(self):
            return Builder()

    class Task:
        radius, short_side_half_size = 0.02, 0.0025

        def __init__(self):
            self.scene = Scene()

        def _load_scene(self, options):
            self.actors = []
            for name in ["sphere", "bin", "unknown"]:
                builder = self.scene.create_actor_builder()
                if options.get("explicit"):
                    builder.initial_pose = "upstream supplied pose"
                self.actors.append(builder.build(name))
            if options.get("raise"):
                raise RuntimeError("upstream construction failed")

        def _initialize_episode(self, seed):
            return seed

        def _load_agent(self, options, initial_agent_poses=None):
            self.agent_pose = initial_agent_poses

    return Task


def test_only_missing_known_actor_poses_are_patched(task):
    patched = _task_class(task, "PlaceSphere-v1")()
    untouched = task()
    patched._load_scene({})
    untouched._load_scene({})
    assert all(pose is not None for _, pose in patched.actors[:2])
    assert patched.actors[-1] == ("unknown", None)
    assert all(pose is None for _, pose in untouched.actors)
    assert "create_actor_builder" not in vars(patched.scene)
    assert patched._initialize_episode.__func__ is task._initialize_episode


def test_existing_upstream_pose_is_never_overwritten(task):
    env = _task_class(task, "PlaceSphere-v1")()
    env._load_scene({"explicit": True})
    assert all(pose == "upstream supplied pose" for _, pose in env.actors)


def test_scene_factory_restored_even_after_construction_error(task):
    env = _task_class(task, "PlaceSphere-v1")()
    with pytest.raises(RuntimeError, match="upstream construction"):
        env._load_scene({"raise": True})
    assert "create_actor_builder" not in vars(env.scene)


def test_agent_receives_tabletop_base_pose_before_construction(task):
    env = _task_class(task, "PullCubeTool-v1")()
    env._load_agent({})
    assert env.agent_pose.p == [-0.615, 0, 0]


@pytest.mark.parametrize("limit", [None, 301, 1500])
def test_drawing_ink_overrun_rejected_before_native_creation(monkeypatch, limit):
    for name in ["mani_skill", "mani_skill.utils", "mani_skill.utils.registration"]:
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    registry = sys.modules["mani_skill.utils.registration"]
    registry.REGISTERED_ENVS = {
        "DrawTriangle-v1": types.SimpleNamespace(
            cls=type("DrawingTask", (), {"SUPPORTED_ROBOTS": ["panda_stick"], "MAX_DOTS": 300})
        )
    }
    gym = types.SimpleNamespace(spec=lambda _: types.SimpleNamespace(max_episode_steps=300))
    with pytest.raises(ValueError, match="ink budget"):
        make_compatible_env(gym, "DrawTriangle-v1", robot_uids="panda_stick", max_episode_steps=limit)
