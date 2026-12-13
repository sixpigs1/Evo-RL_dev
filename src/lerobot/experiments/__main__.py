import argparse
import json
from pathlib import Path

from .config import load_config
from .runner import run_experiment


def main():
    parser = argparse.ArgumentParser(description="Run a versioned Evo-RL experiment workflow")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate schema and references without running stages",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if args.dry_run:
        print(json.dumps(config, indent=2))
        return
    manifest = run_experiment(config, config_path=args.config, run_dir=args.run_dir, resume=args.resume)
    print(json.dumps({"run_id": manifest["run_id"], "status": manifest["status"]}))


if __name__ == "__main__":
    main()
