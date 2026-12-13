"""Supervise existing actor/learner commands without rewriting their algorithms."""

import importlib.util
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from .storage import artifact, atomic_json


def _stop(process):
    if process.poll() is not None:
        return
    try:
        if os.name != "nt":
            os.killpg(process.pid, signal.SIGINT)
        else:
            process.terminate()
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if os.name != "nt":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait()


def run_services(stage, stage_dir, working_dir, resume, record, persist):
    retry = resume and record["attempts"] > 1
    if retry and any(
        "resume_config" not in item and "resume_args" not in item for item in stage["processes"]
    ):
        raise ValueError("Every interrupted service needs explicit resume_config or resume_args")
    processes, streams = {}, []
    record.setdefault("services", {})
    started = time.monotonic()

    def check():
        if stage.get("timeout_s") and time.monotonic() - started > stage["timeout_s"]:
            raise TimeoutError("Service stage exceeded timeout_s")
        for name, process in processes.items():
            if name != stage["main"] and process.poll() is not None:
                raise RuntimeError(f"Service {name} exited before main process: {process.returncode}")

    try:
        for item in stage["processes"]:
            check()
            name = item["id"]
            if "ready" in item:
                ready = item["ready"]
                try:
                    with socket.create_connection(
                        (ready.get("host", "127.0.0.1"), ready["port"]), timeout=0.2
                    ):
                        pass
                except OSError:
                    pass
                else:
                    raise RuntimeError(f"Readiness port is already in use before launching {name}")
            directory = stage_dir / name
            directory.mkdir(parents=True, exist_ok=True)
            previous = record["services"].get(name, {})
            module = importlib.util.find_spec(item["module"])
            source = (
                artifact(module.origin)
                if module and module.origin and Path(module.origin).is_file()
                else None
            )
            if previous.get("source") and previous["source"] != source:
                raise ValueError(f"Service source changed: {name}")
            config = item.get("resume_config", item.get("config")) if retry else item.get("config")
            args = item.get("resume_args", item.get("args", [])) if retry else item.get("args", [])
            command = [sys.executable, "-m", item["module"]]
            if config is not None:
                path = directory / ("resume_config.json" if retry else "command_config.json")
                atomic_json(path, config)
                command.append(f"--config_path={path}")
            command.extend(str(value) for value in args)
            environment = {
                **os.environ,
                **{key: str(value) for key, value in item.get("env", {}).items()},
            }
            environment["PYTHONPATH"] = (
                str(Path(__file__).resolve().parents[2]) + os.pathsep + environment.get("PYTHONPATH", "")
            )
            stream = (directory / "command.log").open("ab")
            streams.append(stream)
            process = subprocess.Popen(
                command,
                cwd=working_dir,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=os.name != "nt",
            )
            processes[name] = process
            record["services"][name] = {
                "source": source,
                "command": command,
                "pid": process.pid,
                "status": "running",
            }
            persist()
            if "ready" in item:
                ready = item["ready"]
                deadline = time.monotonic() + ready.get("timeout_s", 60)
                while True:
                    check()
                    if process.poll() is not None:
                        raise RuntimeError(f"{name} exited before becoming ready")
                    try:
                        with socket.create_connection(
                            (ready.get("host", "127.0.0.1"), ready["port"]), timeout=0.2
                        ):
                            break
                    except OSError as exc:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"{name} did not become ready") from exc
                        time.sleep(0.1)
        main = processes[stage["main"]]
        while main.poll() is None:
            check()
            time.sleep(0.1)
        if main.returncode:
            raise subprocess.CalledProcessError(main.returncode, record["services"][stage["main"]]["command"])
        record["services"][stage["main"]]["status"] = "succeeded"
    finally:
        for name, process in processes.items():
            requested = process.poll() is None
            _stop(process)
            record["services"][name].update(
                returncode=process.returncode,
                status="stopped_by_runner"
                if requested
                else "succeeded"
                if process.returncode == 0
                else "failed",
            )
        for stream in streams:
            stream.close()
        persist()
    outputs = {name + "_log": str(stage_dir / name / "command.log") for name in processes}
    for name, value in stage.get("artifacts", {}).items():
        path = Path(value)
        if not path.is_absolute():
            path = stage_dir / path
        if not path.resolve().is_relative_to(stage_dir.parent.parent.resolve()) or not path.exists():
            raise ValueError(f"Missing or external service artifact: {path}")
        outputs[name] = str(path.absolute())
    return outputs
