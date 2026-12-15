"""Run ShapeSorter R2 value training with isolated attempts and numerical replay."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def verified_snapshot(output, ranks):
    manifests = list(output.glob("numerical_failures/step-*/complete.json"))
    if len(manifests) != 1:
        raise RuntimeError(f"Expected exactly one completed snapshot under {output}")
    manifest = manifests[0]
    record = json.loads(manifest.read_text())
    expected = {"pre-update-state.pt", *(f"rank-{i}.pt" for i in range(ranks))}
    if set(record["sizes"]) != expected or any(
        size <= 0 or (manifest.parent / name).stat().st_size != size
        for name, size in record["sizes"].items()
    ):
        raise RuntimeError(f"Invalid snapshot: {manifest}")
    return record["step"], manifest.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--port", type=int, default=29871)
    parser.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    args = parser.parse_args()
    devices = args.devices.split(",")
    ranks = len(devices)
    if ranks not in (1, 2, 4, 8) or len(set(devices)) != ranks:
        parser.error("Select 1, 2, 4 or 8 unique cards")
    cfg = json.loads(args.config.read_text())
    if cfg["resume"] or cfg["wandb"]["mode"] not in ("local", "online") or cfg["value"]["device"] != "musa":
        parser.error("Expected a fresh MUSA configuration with local or online SwanLab")
    online = cfg["wandb"]["mode"] == "online"
    if online and not os.getenv("SWANLAB_API_KEY"):
        parser.error("Online SwanLab requires SWANLAB_API_KEY")
    folder = Path(cfg["output_dir"]).resolve()
    storage = Path(os.getenv("EVORL_STORAGE", "/workspace/storage"))
    if not set(devices) <= set("01234567"):
        parser.error("Expected physical S5000 IDs 0 through 7")
    locks = [(storage / f".gpu-test-{device}.lock").open("a") for device in sorted(devices)]
    for lock in locks:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    folder.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, MUSA_VISIBLE_DEVICES=args.devices)
    env.pop("EVORL_VALUE_REPLAY", None)
    attempted = set()
    job = cfg["job_name"]
    for number in range(cfg["steps"] + 1):
        if online:
            import time
            while subprocess.run(["timeout", "10", "getent", "ahostsv4", "api.swanlab.cn"],
                                 stdout=subprocess.DEVNULL).returncode:
                print("Waiting for SwanLab DNS", flush=True)
                time.sleep(60)
        subprocess.run([sys.executable, "tools/musa/gpu_guard.py", "--devices", args.devices,
                        "--timeout", "0"], cwd=ROOT, check=True)
        output = folder / f"attempt-{number:03d}"
        cfg.update(output_dir=str(output), job_name=f"{job}-{output.name}")
        config = output.with_suffix(".json")
        config.write_text(json.dumps(cfg, indent=2))
        command = ["bash", "tools/musa/run.sh", "value", "accelerate", "launch",
                   "--config_file", f"tools/musa/configs/{ranks}gpu.yaml",
                   "--num_processes", str(ranks), "--main_process_port", str(args.port),
                   "-m", "lerobot.scripts.lerobot_value_train", f"--config_path={config}"]
        with output.with_suffix(".log").open("x") as log:
            result = subprocess.run(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode == 0:
            print(f"Completed {output}")
            return
        if online and not (output / "numerical_failures").exists():
            log_text = output.with_suffix(".log").read_text(errors="replace")
            if "NameResolutionError" in log_text and "api.swanlab.cn" in log_text and "Start value training" not in log_text:
                print("Retrying SwanLab startup after DNS failure", flush=True)
                time.sleep(60)
                continue
        step, snapshot = verified_snapshot(output, ranks)
        if step in attempted:
            raise RuntimeError(f"Repeated nonfinite update {step}: {snapshot}")
        attempted.add(step)
        env["EVORL_VALUE_REPLAY"] = str(snapshot)
        print(f"Retrying update {step} from {snapshot}", flush=True)


if __name__ == "__main__":
    main()
