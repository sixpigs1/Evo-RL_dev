from unittest.mock import patch

import pytest

from lerobot.envs import libero_worker as worker


@pytest.mark.parametrize("platform,expected", [("darwin", "cgl"), ("linux", "egl"), ("win32", "glfw")])
def test_native_default(platform, expected):
    with (
        patch.dict(worker.os.environ, {}, clear=True),
        patch.object(worker.sys, "platform", platform),
        patch.object(worker.subprocess, "Popen") as launch,
    ):
        worker.Worker("python")
        assert launch.call_args.kwargs["env"]["MUJOCO_GL"] == expected


@pytest.mark.parametrize("platform", ["darwin", "linux", "win32"])
def test_explicit_backend_is_preserved(platform):
    with (
        patch.dict(worker.os.environ, {"MUJOCO_GL": "disable"}, clear=True),
        patch.object(worker.sys, "platform", platform),
        patch.object(worker.subprocess, "Popen") as launch,
    ):
        worker.Worker("python", config_dir="/configuration")
        assert launch.call_args.kwargs["env"]["MUJOCO_GL"] == "disable"
        assert launch.call_args.kwargs["env"]["LIBERO_CONFIG_PATH"] == "/configuration"
