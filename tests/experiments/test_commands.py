import json
import subprocess
from pathlib import Path

import pytest

from lerobot.experiments.runner import run_experiment
from lerobot.experiments.storage import load_checkpoint, save_checkpoint

CHILD = """
import argparse, json, sys, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--config_path')
args, extra=p.parse_known_args()
cfg=json.loads(Path(args.config_path).read_text())
if cfg.get('service'):
    import socket
    listener=socket.socket()
    listener.bind(('127.0.0.1',cfg['port']))
    listener.listen()
    while True: time.sleep(.1)
if cfg.get('sleep'): time.sleep(30)
counter=Path(cfg['counter'])
counter.write_text(str(int(counter.read_text())+1) if counter.exists() else '1')
if cfg.get('fail'): sys.exit(4)
Path(cfg['output']).write_text(json.dumps({'extra':extra,'seed':cfg['seed']}))
"""


def setup(tmp_path, monkeypatch, *, fail=False, resume=True):
    module = tmp_path / "experiment_test_child.py"
    module.write_text(CHILD)
    monkeypatch.syspath_prepend(str(tmp_path))
    settings = {
        "counter": str(tmp_path / "counter"),
        "output": "${stage_dir}/result.json",
        "seed": "${seed}",
        "fail": fail,
    }
    stage = {
        "id": "legacy",
        "kind": "command",
        "module": "experiment_test_child",
        "config": settings,
        "args": ["--literal=hello;echo untouched"],
        "artifacts": {"result": "result.json"},
        "env": {"PYTHONPATH": str(tmp_path)},
    }
    if resume:
        stage["resume_config"] = {**settings, "fail": False}
    config = {
        "schema_version": 1,
        "name": "command",
        "seed": 5,
        "working_dir": str(tmp_path),
        "stages": [stage],
    }
    return config


def invoke(config, tmp_path, resume=False):
    return run_experiment(
        config,
        config_path=tmp_path / "workflow.json",
        run_dir=tmp_path / "run",
        resume=resume,
    )


def test_command_uses_argument_array_and_completed_output(tmp_path, monkeypatch):
    config = setup(tmp_path, monkeypatch)
    result = invoke(config, tmp_path)
    output = Path(result["stages"]["legacy"]["outputs"]["result"])
    assert json.loads(output.read_text()) == {
        "extra": ["--literal=hello;echo untouched"],
        "seed": 5,
    }
    invoke(config, tmp_path, resume=True)
    assert (tmp_path / "counter").read_text() == "1"


def test_completed_input_is_checked_even_when_output_has_same_name(tmp_path, monkeypatch):
    config = setup(tmp_path, monkeypatch)
    source = tmp_path / "input.txt"
    source.write_text("original")
    config["stages"][0]["inputs"] = {"result": str(source)}
    invoke(config, tmp_path)
    source.write_text("changed")
    with pytest.raises(ValueError, match="Completed input/output changed"):
        invoke(config, tmp_path, True)
    assert (tmp_path / "counter").read_text() == "1"


def test_stage_cannot_succeed_after_mutating_declared_input(tmp_path, monkeypatch):
    config = setup(tmp_path, monkeypatch)
    source = tmp_path / "input.txt"
    source.write_text("original")
    stage = config["stages"][0]
    stage["inputs"] = {"dataset": str(source)}
    stage["config"]["output"] = str(source)
    stage["artifacts"] = {}
    with pytest.raises(ValueError, match="Input changed during stage execution"):
        invoke(config, tmp_path)
    manifest = json.loads((tmp_path / "run/manifest.json").read_text())
    assert manifest["stages"]["legacy"]["status"] == "failed"


def test_failed_command_resumes_with_explicit_configuration(tmp_path, monkeypatch):
    config = setup(tmp_path, monkeypatch, fail=True)
    with pytest.raises(subprocess.CalledProcessError):
        invoke(config, tmp_path)
    result = invoke(config, tmp_path, resume=True)
    assert result["status"] == "succeeded"
    assert result["stages"]["legacy"]["attempts"] == 2
    assert (tmp_path / "counter").read_text() == "2"


def test_failed_command_without_resume_instructions_does_not_restart(tmp_path, monkeypatch):
    config = setup(tmp_path, monkeypatch, fail=True, resume=False)
    with pytest.raises(subprocess.CalledProcessError):
        invoke(config, tmp_path)
    with pytest.raises(ValueError, match="explicit resume"):
        invoke(config, tmp_path, resume=True)
    assert (tmp_path / "counter").read_text() == "1"


def test_timeout_stops_child_and_records_failure(tmp_path, monkeypatch):
    config = setup(tmp_path, monkeypatch)
    config["stages"][0]["config"]["sleep"] = True
    config["stages"][0]["timeout_s"] = 1
    with pytest.raises(TimeoutError):
        invoke(config, tmp_path)
    manifest = json.loads((tmp_path / "run/manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert not (tmp_path / "counter").exists()
    assert not (tmp_path / "run/.run.lock").exists()


def test_checkpoint_integrity(tmp_path):
    path = tmp_path / "state.pkl"
    save_checkpoint(path, {"step": 8})
    assert load_checkpoint(path) == {"step": 8}
    path.write_bytes(path.read_bytes()[:-1] + b"X")
    with pytest.raises(ValueError, match="integrity"):
        load_checkpoint(path)


def test_command_mutates_only_its_versioned_input_copy(tmp_path, monkeypatch):
    config = setup(tmp_path, monkeypatch)
    source = tmp_path / "original.txt"
    source.write_text("immutable input")
    stage = config["stages"][0]
    stage["copy_inputs"] = {"dataset": str(source)}
    stage["config"]["output"] = "${stage_dir}/inputs/dataset"
    stage["artifacts"] = {"dataset": "inputs/dataset"}
    result = invoke(config, tmp_path)
    assert source.read_text() == "immutable input"
    copied = Path(result["stages"]["legacy"]["outputs"]["dataset"])
    assert json.loads(copied.read_text())["seed"] == 5
    assert invoke(config, tmp_path, True)["status"] == "succeeded"


def test_supervised_service_readiness_and_cleanup(tmp_path, monkeypatch):
    import socket

    config = setup(tmp_path, monkeypatch)
    main = config["stages"][0]
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    peer = {
        "id": "learner",
        "module": main["module"],
        "env": main["env"],
        "config": {"service": True, "port": port},
        "ready": {"port": port, "timeout_s": 5},
    }
    actor = {key: value for key, value in main.items() if key in {"module", "env", "config", "args"}}
    actor["id"] = "actor"
    config["stages"] = [
        {
            "id": "online",
            "kind": "services",
            "main": "actor",
            "processes": [peer, actor],
            "artifacts": {"result": "result.json"},
            "timeout_s": 10,
        }
    ]
    result = invoke(config, tmp_path)
    services = result["stages"]["online"]["services"]
    assert services["learner"]["status"] == "stopped_by_runner"
    assert services["actor"]["returncode"] == 0
    assert result["status"] == "succeeded"


def test_early_service_exit_stops_main(tmp_path, monkeypatch):
    config = setup(tmp_path, monkeypatch)
    main = config["stages"][0]
    peer = {
        "id": "learner",
        "module": main["module"],
        "env": main["env"],
        "config": main["config"],
    }
    actor = {
        "id": "actor",
        "module": main["module"],
        "env": main["env"],
        "config": {"sleep": True},
    }
    config["stages"] = [
        {
            "id": "online",
            "kind": "services",
            "main": "actor",
            "processes": [peer, actor],
        }
    ]
    with pytest.raises(RuntimeError, match="exited before main"):
        invoke(config, tmp_path)
    result = json.loads((tmp_path / "run/manifest.json").read_text())
    assert result["status"] == "failed"
    assert all(item["returncode"] is not None for item in result["stages"]["online"]["services"].values())


def test_directory_artifacts_track_checkpoint_symlink_targets(tmp_path):
    from lerobot.experiments.storage import artifact

    output = tmp_path / "output"
    output.mkdir()
    first = output / "step1"
    first.write_text("weights1")
    second = output / "step2"
    second.write_text("weights2")
    link = output / "last"
    link.symlink_to("step1")
    before = artifact(output)
    link.unlink()
    link.symlink_to("step2")
    assert artifact(output) != before
    (output / "cycle").symlink_to(".")
    with pytest.raises(ValueError, match="cycle"):
        artifact(output)
