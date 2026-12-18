"""One configuration for native plugins and existing Evo-RL command stages."""

import copy
import datetime as dt
import importlib.util
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

from .api import AlgorithmContext, AlgorithmMode, Transition
from .config import resolve, validate
from .data import open_dataset, save_transitions
from .loops import action_output, train_offline, train_online
from .plugins import factory_fingerprint, load_factory, make_algorithm
from .services import run_services
from .storage import (
    Metrics,
    RunLock,
    artifact,
    atomic_json,
    digest,
    git_provenance,
    installed_packages,
    load_checkpoint,
    restore_rng,
    rng_state,
    save_checkpoint,
    seed_all,
)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def absolute(path, base):
    value = Path(path).expanduser()
    return Path(os.path.abspath(value if value.is_absolute() else base / value))


def _algorithm_checkpoint(algorithm, algorithm_config, env_spec, state, metrics):
    return {
        "schema_version": 1,
        "algorithm_config": algorithm_config,
        "environment_spec": env_spec,
        "algorithm_state": algorithm.state_dict(),
        "loop_state": state,
        "generator_state": algorithm.context.rng.bit_generator.state,
        "global_rng": rng_state(),
        **metrics.position(),
    }


def _record_input(record, key, path):
    fingerprint = artifact(path)
    previous = record.setdefault("inputs", {}).get(key)
    if previous is not None and previous != fingerprint:
        raise ValueError(f"Dataset contents changed or input was altered: {key}")
    record["inputs"][key] = fingerprint


def _restore(path, algorithm, algorithm_config, env_spec):
    checkpoint = load_checkpoint(path)
    if checkpoint["schema_version"] != 1 or checkpoint["algorithm_config"] != algorithm_config:
        raise ValueError("Checkpoint algorithm configuration differs")
    if checkpoint["environment_spec"] != env_spec:
        raise ValueError("Checkpoint environment/action specification differs")
    algorithm.load_state_dict(checkpoint["algorithm_state"])
    algorithm.context.rng.bit_generator.state = checkpoint["generator_state"]
    restore_rng(checkpoint["global_rng"])
    return checkpoint


def _native(stage, stage_dir, base, seed, record, persist, resume):
    environment_config = copy.deepcopy(stage["environment"])
    parameters = environment_config.get("parameters", {})
    if environment_config["factory"] == "lerobot.experiments.environments:make_mujoco":
        robot = parameters.get("robot", {})
        if robot.get("assets"):
            robot["assets"] = str(absolute(robot["assets"], base))
        if robot.get("state_dir"):
            raise ValueError("Use the experiment collection dataset; robot.state_dir is managed separately")
    fingerprints = {
        "algorithm": factory_fingerprint(stage["algorithm"]["factory"]),
        "environment": factory_fingerprint(environment_config["factory"]),
    }
    if stage.get("dataset", {}).get("format") == "plugin":
        fingerprints["dataset"] = factory_fingerprint(stage["dataset"]["factory"])
    if record.get("plugins") and record["plugins"] != fingerprints:
        raise ValueError("Plugin source changed since the previous stage attempt")
    record["plugins"] = fingerprints
    persist()
    env = load_factory(environment_config["factory"])(parameters)
    algorithm = None
    try:
        seed_all(seed)
        context = AlgorithmContext(
            seed,
            stage["algorithm"].get("parameters", {}),
            env.spec,
            np.random.default_rng(seed),
            env,
        )
        record["environment_spec"] = env.spec
        persist()
        algorithm = make_algorithm(stage["algorithm"]["factory"], context)
        if hasattr(algorithm, "expert_selection"):
            record["expert_selection"] = copy.deepcopy(algorithm.expert_selection)
            persist()
        checkpoint_path = stage_dir / "checkpoint.pkl"
        checkpoint = None
        if resume and checkpoint_path.exists() and stage["kind"] != "evaluate":
            checkpoint = _restore(checkpoint_path, algorithm, stage["algorithm"], env.spec)
        metrics = Metrics(stage_dir / "metrics.jsonl", checkpoint)
        if stage["kind"] == "train":
            training = stage["training"]
            if algorithm.mode.value != training["mode"]:
                raise ValueError("Configured training.mode differs from algorithm.mode")
            state = checkpoint["loop_state"] if checkpoint else None

            def on_step(state, values):
                metrics.write(
                    {
                        "updates": state["updates"],
                        "interactions": state["interactions"],
                        **values,
                    }
                )
                step = state["updates"] if algorithm.mode == AlgorithmMode.OFFLINE else state["interactions"]
                if step % stage.get("checkpoint_every", 100) == 0:
                    save_checkpoint(
                        checkpoint_path,
                        _algorithm_checkpoint(
                            algorithm,
                            stage["algorithm"],
                            env.spec,
                            state,
                            metrics,
                        ),
                    )

            if algorithm.mode == AlgorithmMode.OFFLINE:
                dataset_config = copy.deepcopy(stage["dataset"])
                if dataset_config["format"] != "plugin":
                    dataset_config["path"] = str(absolute(dataset_config["path"], base))
                    _record_input(record, "dataset", dataset_config["path"])
                persist()
                state = train_offline(algorithm, open_dataset(dataset_config), training, state, on_step)
            else:
                state = train_online(algorithm, env, training, state, on_step)
            save_checkpoint(
                checkpoint_path,
                _algorithm_checkpoint(
                    algorithm,
                    stage["algorithm"],
                    env.spec,
                    state,
                    metrics,
                ),
            )
            atomic_json(
                stage_dir / "summary.json",
                {
                    "mode": algorithm.mode.value,
                    "updates": state["updates"],
                    "interactions": state["interactions"],
                },
            )
            return {
                "checkpoint": str(checkpoint_path),
                "summary": str(stage_dir / "summary.json"),
                "metrics": str(metrics.path),
            }
        if stage["kind"] == "evaluate" and stage.get("checkpoint"):
            source = absolute(stage["checkpoint"], base)
            _record_input(record, "checkpoint", source)
            _restore(source, algorithm, stage["algorithm"], env.spec)
            # Evaluation uses its own seeds, not the training RNG cursor.
            context.rng = np.random.default_rng(seed)
            seed_all(seed)
            persist()
        state = (
            checkpoint["loop_state"]
            if checkpoint
            else {"episodes": 0, "transitions": [], "indices": [], "results": []}
        )
        for index in range(state["episodes"], stage.get("episodes", 1)):
            episode_seed = (stage.get("start_seed", 10000) if stage["kind"] == "evaluate" else seed) + index
            observation, _ = env.reset(seed=episode_seed)
            algorithm.reset()
            transitions = []
            reward_sum, success, failure_reason = 0.0, False, ""
            started = time.perf_counter()
            for step in range(stage.get("max_steps", 300)):
                before = copy.deepcopy(observation)
                output = action_output(algorithm, observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(output.action)
                if not np.isfinite(reward):
                    raise ValueError("Environment reward is not finite")
                executed = np.asarray(info.get("executed_action", output.action), dtype=np.float32)
                if executed.shape != output.action.shape or not np.isfinite(executed).all():
                    raise ValueError("Invalid executed action")
                if step + 1 == stage.get("max_steps", 300) and not terminated:
                    truncated = True
                if stage["kind"] == "collect":
                    transitions.append(
                        Transition(
                            before,
                            executed.copy(),
                            float(reward),
                            copy.deepcopy(observation),
                            bool(terminated),
                            bool(truncated),
                            output.extras,
                        )
                    )
                reward_sum += float(reward)
                success = bool(info.get("is_success", False))
                failure_reason = str(info.get("failure_reason", ""))
                if terminated or truncated:
                    break
            row = {
                "episode": index,
                "seed": episode_seed,
                "steps": step + 1,
                "success": success,
                "reward": reward_sum,
                "failure_reason": failure_reason or ("timeout" if truncated else ""),
                "seconds": time.perf_counter() - started,
            }
            if hasattr(algorithm, "expert_diagnostics"):
                row["expert"] = copy.deepcopy(algorithm.expert_diagnostics)
            state["results"].append(row)
            state["episodes"] += 1
            if stage["kind"] == "collect":
                state["transitions"].extend(transitions)
                state["indices"].extend([index] * len(transitions))
            metrics.write(row)
            if stage["kind"] == "collect":
                # Collection commits at episode boundaries; interrupted episodes rerun.
                save_checkpoint(
                    checkpoint_path,
                    _algorithm_checkpoint(
                        algorithm,
                        stage["algorithm"],
                        env.spec,
                        state,
                        metrics,
                    ),
                )
        results = state["results"]
        summary = {
            "controller": stage["algorithm"]["factory"],
            "episodes": len(results),
            "successes": sum(row["success"] for row in results),
            "per_episode": results,
        }
        summary["success_rate"] = summary["successes"] / len(results)
        summary_path = stage_dir / "summary.json"
        atomic_json(summary_path, summary)
        outputs = {"summary": str(summary_path), "metrics": str(metrics.path)}
        if stage["kind"] == "collect":
            path = stage_dir / "dataset.npz"
            save_transitions(path, state["transitions"], state["indices"])
            outputs["dataset"] = str(path)
        return outputs
    finally:
        try:
            if algorithm is not None:
                algorithm.close()
        finally:
            env.close()


def _command(stage, stage_dir, working_dir, base, resume, record, persist):
    for name, value in stage.get("copy_inputs", {}).items():
        source = absolute(value, base)
        _record_input(record, "copy_" + name, source)
        persist()
        target = stage_dir / "inputs" / name
        if target.exists():
            if not resume:
                raise FileExistsError(f"Copied input already exists: {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
            pending = Path(temporary) / "data"
            if source.is_dir():
                shutil.copytree(source, pending)
            else:
                shutil.copyfile(source, pending)
            if artifact(source) != record["inputs"]["copy_" + name]:
                raise ValueError("Source dataset changed while being copied")
            pending.replace(target)
    if resume and record.get("attempts", 0) > 1:
        if "resume_args" not in stage and "resume_config" not in stage:
            raise ValueError(
                "Interrupted command needs explicit resume_args or resume_config; refusing an unsafe rerun"
            )
        config = stage.get("resume_config", stage.get("config"))
        arguments = stage.get("resume_args", stage.get("args", []))
    else:
        config, arguments = stage.get("config"), stage.get("args", [])
    command = [sys.executable, "-m", stage["module"]]
    if config is not None:
        config_path = stage_dir / ("resume_config.json" if resume else "command_config.json")
        atomic_json(config_path, config)
        command.append(f"--config_path={config_path}")
    command.extend(str(arg) for arg in arguments)
    environment = {
        **os.environ,
        **{key: str(value) for key, value in stage.get("env", {}).items()},
    }
    # Keep this checkout importable even when the command uses a different cwd.
    source = str(Path(__file__).resolve().parents[2])
    environment["PYTHONPATH"] = source + os.pathsep + environment.get("PYTHONPATH", "")
    module = importlib.util.find_spec(stage["module"])
    fingerprint = (
        artifact(module.origin) if module and module.origin and Path(module.origin).is_file() else None
    )
    if record.get("command_source") and record["command_source"] != fingerprint:
        raise ValueError("Command module source changed")
    record["command_source"] = fingerprint
    record["command"] = command
    persist()
    process = None
    started = time.monotonic()
    with (stage_dir / "command.log").open("ab") as log:
        try:
            process = subprocess.Popen(
                command,
                cwd=working_dir,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=os.name != "nt",
            )
            while process.poll() is None:
                if stage.get("timeout_s") and time.monotonic() - started > stage["timeout_s"]:
                    raise TimeoutError(f"Stage exceeded {stage['timeout_s']} seconds")
                time.sleep(0.1)
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command)
        finally:
            if process is not None and process.poll() is None:
                if os.name != "nt":
                    os.killpg(process.pid, signal.SIGTERM)
                else:
                    process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    if os.name != "nt":
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
                    process.wait()
    outputs = {"log": str(stage_dir / "command.log")}
    for key, value in stage.get("artifacts", {}).items():
        candidate = absolute(value, stage_dir)
        # Stages may refer to inputs elsewhere, but declared managed outputs stay in the run.
        if not candidate.resolve().is_relative_to(stage_dir.parent.parent.resolve()):
            raise ValueError("Command artifacts must be inside the run directory")
        if not candidate.exists():
            raise FileNotFoundError(candidate)
        outputs[key] = str(candidate)
    return outputs


def run_experiment(config, *, config_path, run_dir=None, resume=False):
    config = validate(copy.deepcopy(config))
    base = Path(config_path).resolve().parent
    working_dir = absolute(config.get("working_dir", str(Path(__file__).resolve().parents[3])), base)
    if run_dir is None:
        if resume:
            raise ValueError("Resume requires --run-dir")
        parent = absolute(config.get("output_root", "outputs/experiments"), base)
        run_dir = parent / (
            config["name"]
            + "-"
            + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
            + "-"
            + uuid.uuid4().hex[:8]
        )
    run_dir = Path(run_dir).resolve()
    if resume:
        if not (run_dir / "manifest.json").is_file():
            raise ValueError("Cannot resume without manifest.json")
    else:
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(exist_ok=False)
    with RunLock(run_dir):
        provenance = git_provenance(working_dir, run_dir)
        packages = installed_packages()
        if resume:
            manifest = json.loads((run_dir / "manifest.json").read_text())
            if manifest["config_sha256"] != digest(config):
                raise ValueError("Experiment configuration changed; start a new run")
            if manifest["git"] != provenance or manifest["packages"] != packages:
                raise ValueError("Code or installed package versions changed; start a new run")
            if manifest["python"] != sys.version or manifest["platform"] != platform.platform():
                raise ValueError("Python/platform changed; start a new run")
            if manifest["base_dir"] != str(base):
                raise ValueError("Configuration base directory changed")
        else:
            manifest = {
                "schema_version": 1,
                "run_id": run_dir.name,
                "created_at": now(),
                "status": "running",
                "config_sha256": digest(config),
                "git": provenance,
                "packages": packages,
                "base_dir": str(base),
                "python": sys.version,
                "platform": platform.platform(),
                "seed": config.get("seed", 0),
                "runtime": {
                    key: os.environ[key]
                    for key in (
                        "MUJOCO_GL",
                        "CUDA_VISIBLE_DEVICES",
                        "LEROBOT_MENAGERIE_ROOT",
                    )
                    if key in os.environ
                },
                "stages": {stage["id"]: {"status": "pending", "attempts": 0} for stage in config["stages"]},
            }
            atomic_json(run_dir / "config.json", config)
            if provenance["commit"]:
                diff = subprocess.run(
                    ["git", "diff", "--binary", "HEAD"],
                    cwd=working_dir,
                    check=True,
                    capture_output=True,
                ).stdout
                (run_dir / "source.diff").write_bytes(diff)
                for name, _ in provenance["untracked_sources"]:
                    target = run_dir / "source_snapshot" / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes((Path(provenance["root"]) / name).read_bytes())

        def persist():
            manifest["updated_at"] = now()
            atomic_json(run_dir / "manifest.json", manifest)

        references = {
            "run_dir": str(run_dir),
            "seed": config.get("seed", 0),
            "stages": {},
        }
        manifest["status"] = "running"
        persist()
        for original in config["stages"]:
            name = original["id"]
            record = manifest["stages"][name]
            if record["status"] == "invalid":
                manifest["status"] = "failed"
                persist()
                raise ValueError(
                    f"Stage {name} has altered completed outputs; inspect manually or start a new run"
                )
            if record["status"] == "succeeded":
                try:
                    for key, proof in [
                        *record.get("inputs", {}).items(),
                        *record["artifacts"].items(),
                    ]:
                        if artifact(proof["path"]) != proof:
                            raise ValueError(f"Completed input/output changed: {name}.{key}")
                    for proof in record.get("plugins", {}).values():
                        if factory_fingerprint(proof["factory"]) != proof:
                            raise ValueError(f"Completed plugin changed: {proof['factory']}")
                    proof = record.get("command_source")
                    if proof and artifact(proof["path"]) != proof:
                        raise ValueError(f"Command module source changed: {name}")
                    for service in record.get("services", {}).values():
                        proof = service.get("source")
                        if proof and artifact(proof["path"]) != proof:
                            raise ValueError(f"Service module source changed: {name}")
                except Exception as exc:
                    record.update(status="invalid", error=str(exc))
                    manifest["status"] = "failed"
                    persist()
                    raise
                references["stages"][name] = record["outputs"]
                continue
            stage_dir = run_dir / "stages" / name
            stage_dir.mkdir(parents=True, exist_ok=True)
            references["stage_dir"] = str(stage_dir)
            references["seed"] = original.get("seed", config.get("seed", 0))
            stage = resolve(original, references)
            if stage["kind"] not in {"command", "services"}:
                stage.setdefault("environment", resolve(config.get("environment"), references))
            record.update(status="running", started_at=now(), attempts=record["attempts"] + 1)
            atomic_json(stage_dir / "effective_config.json", stage)
            persist()
            try:
                if git_provenance(working_dir, run_dir) != provenance:
                    raise ValueError("Repository changed while experiment was running")
                for key, value in stage.get("inputs", {}).items():
                    _record_input(record, key, absolute(value, base))
                persist()
                if stage["kind"] == "command":
                    outputs = _command(stage, stage_dir, working_dir, base, resume, record, persist)
                elif stage["kind"] == "services":
                    outputs = run_services(stage, stage_dir, working_dir, resume, record, persist)
                else:
                    outputs = _native(
                        stage,
                        stage_dir,
                        base,
                        references["seed"],
                        record,
                        persist,
                        resume,
                    )
                for key, proof in record.get("inputs", {}).items():
                    if artifact(proof["path"]) != proof:
                        raise ValueError(f"Input changed during stage execution: {key}")
                if git_provenance(working_dir, run_dir) != provenance or installed_packages() != packages:
                    raise ValueError("Code or packages changed during stage execution")
                record.update(
                    status="succeeded",
                    finished_at=now(),
                    outputs=outputs,
                    artifacts={key: artifact(value) for key, value in outputs.items()},
                )
                record.pop("error", None)
                references["stages"][name] = outputs
                persist()
            except BaseException as exc:
                status = "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
                record.update(
                    status=status,
                    finished_at=now(),
                    error=f"{type(exc).__name__}: {exc}",
                )
                manifest["status"] = status
                persist()
                raise
        manifest.update(status="succeeded", finished_at=now())
        persist()
    return manifest
