"""Low-memory launcher for the cached-state LIBERO-Plus expert sweep."""

import importlib.util
from pathlib import Path
import sys


def main():
    # Load the same environment classes without initializing the policy
    # and hardware configuration registry in every parallel worker.
    env_source = Path(__file__).resolve().parents[2] / "src" / "lerobot" / "envs"
    for name in ("libero", "libero_expert"):
        qualified_name = f"lerobot.envs.{name}"
        spec = importlib.util.spec_from_file_location(qualified_name, env_source / f"{name}.py")
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {qualified_name} from {env_source}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified_name] = module
        spec.loader.exec_module(module)

    from benchmark_plus import main as run_benchmark

    run_benchmark()


if __name__ == "__main__":
    main()
