"""Strict JSON workflow configuration with references to earlier stage outputs."""

import json
import re
from pathlib import Path

KINDS = {"collect", "train", "evaluate", "command", "services"}
REFERENCE = re.compile(r"\$\{([a-zA-Z0-9_.]+)\}")


def _keys(value, allowed, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {label} keys: {sorted(unknown)}")


def _positive(value, label, *, zero=False):
    if type(value) is not int or value < (0 if zero else 1):
        raise ValueError(f"{label} must be a {'nonnegative' if zero else 'positive'} integer")


def _plugin(value, label):
    _keys(value, {"factory", "parameters"}, label)
    if not isinstance(value.get("factory"), str) or value["factory"].count(":") != 1:
        raise ValueError(f"{label}.factory must be module:factory")
    if not isinstance(value.get("parameters", {}), dict):
        raise ValueError(f"{label}.parameters must be an object")


def _command_fields(stage):
    if not isinstance(stage.get("module"), str) or not re.fullmatch(
        r"[a-zA-Z_]\w*(\.[a-zA-Z_]\w*)*", stage["module"]
    ):
        raise ValueError("command.module must be an importable module name")
    for key in ("args", "resume_args"):
        if key in stage and (
            not isinstance(stage[key], list) or not all(isinstance(v, str) for v in stage[key])
        ):
            raise ValueError(f"{key} must be a list of argument strings")
    for key in ("config", "resume_config", "env", "artifacts"):
        if key in stage and not isinstance(stage[key], dict):
            raise ValueError(f"{key} must be an object")
    for key in ("artifacts", "copy_inputs"):
        mapping = stage.get(key, {})
        if not isinstance(mapping, dict) or not all(
            re.fullmatch(r"[a-z][a-z0-9_]*", name) and isinstance(value, str)
            for name, value in mapping.items()
        ):
            raise ValueError(f"{key} must map lowercase names to paths")
    if "timeout_s" in stage:
        _positive(stage["timeout_s"], "timeout_s")


def validate(config):
    _keys(
        config,
        {
            "schema_version",
            "name",
            "seed",
            "output_root",
            "working_dir",
            "environment",
            "stages",
        },
        "experiment",
    )
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ValueError("schema_version must be 1")
    if not isinstance(config.get("name"), str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", config["name"]):
        raise ValueError("name must contain letters, digits, underscores or hyphens")
    _positive(config.get("seed", 0), "seed", zero=True)
    if "environment" in config:
        _plugin(config["environment"], "environment")
    if not isinstance(config.get("stages"), list) or not config["stages"]:
        raise ValueError("stages must be a nonempty list")
    previous = set()
    for stage in config["stages"]:
        kind = stage.get("kind") if isinstance(stage, dict) else None
        if kind not in KINDS:
            raise ValueError(f"Stage kind must be one of {sorted(KINDS)}")
        common = {"id", "kind", "seed", "inputs"}
        allowed = {
            "collect": {"algorithm", "environment", "episodes", "max_steps"},
            "train": {
                "algorithm",
                "environment",
                "training",
                "dataset",
                "checkpoint_every",
            },
            "evaluate": {
                "algorithm",
                "environment",
                "checkpoint",
                "episodes",
                "max_steps",
                "start_seed",
            },
            "command": {
                "module",
                "args",
                "config",
                "resume_args",
                "resume_config",
                "artifacts",
                "env",
                "timeout_s",
                "copy_inputs",
            },
            "services": {"processes", "main", "timeout_s", "artifacts"},
        }
        _keys(stage, common | allowed[kind], "stage")
        name = stage.get("id", "")
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in previous:
            raise ValueError("Stage ids must be unique lowercase identifiers")
        for reference in REFERENCE.findall(json.dumps(stage)):
            if reference.startswith("stages."):
                parts = reference.split(".")
                if len(parts) != 3 or parts[1] not in previous:
                    raise ValueError(f"Stage reference must name an earlier stage output: {reference}")
            elif reference not in {"run_dir", "stage_dir", "seed"}:
                raise ValueError(f"Unknown reference {reference}")
        previous.add(name)
        if "inputs" in stage and (
            not isinstance(stage["inputs"], dict)
            or not all(isinstance(v, str) for v in stage["inputs"].values())
        ):
            raise ValueError("inputs must map names to local paths")
        _positive(stage.get("seed", config.get("seed", 0)), "stage seed", zero=True)
        if kind not in {"command", "services"}:
            _plugin(stage.get("algorithm"), "algorithm")
            if "environment" in stage:
                _plugin(stage["environment"], "environment")
            elif "environment" not in config:
                raise ValueError("Native stages require an environment")
        if kind in {"collect", "evaluate"}:
            _positive(stage.get("episodes", 1), "episodes")
            _positive(stage.get("max_steps", 300), "max_steps")
        if kind == "evaluate":
            _positive(stage.get("start_seed", 10000), "start_seed", zero=True)
        if kind == "train":
            training = stage.get("training", {})
            _keys(
                training,
                {
                    "mode",
                    "updates",
                    "steps",
                    "batch_size",
                    "capacity",
                    "learning_starts",
                    "warmup_steps",
                    "updates_per_step",
                    "rollout_steps",
                },
                "training",
            )
            mode = training.get("mode")
            if mode not in {"offline", "off_policy", "on_policy"}:
                raise ValueError("training.mode must be offline, off_policy or on_policy")
            mode_keys = {
                "offline": {"mode", "updates", "batch_size"},
                "off_policy": {
                    "mode",
                    "steps",
                    "batch_size",
                    "capacity",
                    "learning_starts",
                    "warmup_steps",
                    "updates_per_step",
                },
                "on_policy": {"mode", "steps", "rollout_steps"},
            }
            _keys(training, mode_keys[mode], f"{mode} training")
            required = {
                "offline": ["updates", "batch_size"],
                "off_policy": ["steps", "batch_size"],
                "on_policy": ["steps", "rollout_steps"],
            }[mode]
            for key in required:
                _positive(training.get(key), key)
            for key, value in training.items():
                if key != "mode":
                    _positive(value, key, zero=key == "warmup_steps")
            _positive(stage.get("checkpoint_every", 100), "checkpoint_every")
            if mode == "offline" and "dataset" not in stage:
                raise ValueError("Offline training requires a dataset")
            if "dataset" in stage:
                dataset = stage["dataset"]
                _keys(
                    dataset,
                    {"format", "path", "repo_id", "factory", "parameters"},
                    "dataset",
                )
                if dataset.get("format") == "plugin":
                    _keys(dataset, {"format", "factory", "parameters"}, "dataset")
                    _plugin(
                        {k: v for k, v in dataset.items() if k != "format"},
                        "dataset plugin",
                    )
                    if not stage.get("inputs"):
                        raise ValueError("Custom datasets require explicit inputs for data version tracking")
                else:
                    _keys(dataset, {"format", "path", "repo_id"}, "dataset")
                    if dataset.get("format") not in {
                        "npz",
                        "lerobot",
                    } or not dataset.get("path"):
                        raise ValueError("dataset requires format=npz|lerobot and path")
                    if dataset["format"] == "lerobot" and not dataset.get("repo_id"):
                        raise ValueError("LeRobot dataset requires repo_id")
        if kind == "command":
            _command_fields(stage)
        if kind == "services":
            if not isinstance(stage.get("processes"), list) or not stage["processes"]:
                raise ValueError("services requires processes")
            names = set()
            for process in stage["processes"]:
                _keys(
                    process,
                    {
                        "id",
                        "module",
                        "args",
                        "config",
                        "env",
                        "resume_args",
                        "resume_config",
                        "ready",
                    },
                    "service",
                )
                name = process.get("id", "")
                if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in names:
                    raise ValueError("Service ids must be unique lowercase identifiers")
                names.add(name)
                _command_fields(process)
                if "ready" in process:
                    _keys(process["ready"], {"host", "port", "timeout_s"}, "ready")
                    _positive(process["ready"].get("port"), "ready port")
                    if process["ready"]["port"] > 65535:
                        raise ValueError("ready port exceeds 65535")
                    _positive(process["ready"].get("timeout_s", 60), "ready timeout_s")
            if stage.get("main") != stage["processes"][-1]["id"]:
                raise ValueError("services.main must name the last process to launch")
            if "timeout_s" in stage:
                _positive(stage["timeout_s"], "timeout_s")
            artifacts = stage.get("artifacts", {})
            if not isinstance(artifacts, dict) or not all(
                isinstance(k, str) and re.fullmatch(r"[a-z][a-z0-9_]*", k) and isinstance(v, str)
                for k, v in artifacts.items()
            ):
                raise ValueError("services.artifacts must map lowercase names to paths")
    return config


def load_config(path):
    with Path(path).open() as stream:
        return validate(json.load(stream))


def resolve(value, context):
    if isinstance(value, dict):
        return {key: resolve(item, context) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve(item, context) for item in value]
    if not isinstance(value, str):
        return value

    def lookup(name):
        result = context
        try:
            for key in name.split("."):
                result = result[key]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Unavailable workflow reference: {name}") from exc
        return result

    match = REFERENCE.fullmatch(value)
    if match:
        return lookup(match[1])
    return REFERENCE.sub(lambda match: str(lookup(match[1])), value)
