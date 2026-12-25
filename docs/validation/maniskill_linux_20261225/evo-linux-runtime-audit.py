import base64
import hashlib
import importlib.metadata as md
import inspect
import json
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import mani_skill.envs
from mani_skill.examples.motionplanning.panda.motionplanner_stick import PandaStickMotionPlanningSolver
from mani_skill.utils.registration import REGISTERED_ENVS

root = Path("outputs/validation/runtime-audit-20261225")
root.mkdir(parents=True, exist_ok=True)
suite = json.loads(Path("examples/experiments/maniskill_expert_suite.json").read_text())
audit = []
for stage in suite["stages"]:
    p = stage["environment"]["parameters"]
    cls = REGISTERED_ENVS[p["env_id"]].cls
    declared, source = cls.SUPPORTED_ROBOTS, "attribute"
    if declared is None:
        declared = cls.__dict__.get("__annotations__", {}).get("SUPPORTED_ROBOTS")
        source = "annotation"
    audit.append(dict(task=p["env_id"], robot=p["robot_uids"], declared=declared, declaration_source=source,
                      matches=declared is not None and p["robot_uids"] in declared,
                      renderer=p["render_backend"], horizon=p["max_episode_steps"], ink_budget=getattr(cls, "MAX_DOTS", None)))
(root / "task-robot-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
base = PandaStickMotionPlanningSolver.__mro__[1]
metadata = dict(git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                python=platform.python_version(), platform=platform.platform(),
                packages={n: md.version(n) for n in ["mani_skill-nightly", "sapien", "mplib", "torch", "numpy", "gymnasium"]},
                stick_signature=str(inspect.signature(PandaStickMotionPlanningSolver.__init__)),
                base_signature=str(inspect.signature(base.__init__)),
                stick_constructor_source=inspect.getsource(PandaStickMotionPlanningSolver.__init__))
try:
    PandaStickMotionPlanningSolver(object())
except TypeError as error:
    metadata["minimal_constructor_without_environment"] = str(error)
(root / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
records = []
for package in ["mani_skill-nightly", "sapien"]:
    dist = md.distribution(package)
    for entry in dist.files:
        name = str(entry)
        selected = (package == "mani_skill-nightly" and name.endswith(".py") and any(
            x in name for x in ["/envs/tasks/tabletop/", "/envs/tasks/drawing/", "/examples/motionplanning/", "/utils/building/"]
        )) or (package == "sapien" and "pysapien" in name and name.endswith(".so"))
        if not selected or entry.hash is None:
            continue
        raw = dist.locate_file(entry).read_bytes()
        actual = base64.urlsafe_b64encode(hashlib.new(entry.hash.mode, raw).digest()).rstrip(b"=").decode()
        records.append(dict(package=package, file=name, sha256=hashlib.sha256(raw).hexdigest(),
                            matches_installed_record=actual == entry.hash.value))
(root / "upstream-integrity.json").write_text(json.dumps(records, indent=2) + "\n")
print("Robot matches:", sum(x["matches"] for x in audit), "/", len(audit))
print("Upstream records:", len(records), "mismatches:", [x["file"] for x in records if not x["matches_installed_record"]])
print("Base constructor:", metadata["base_signature"])
print("Minimal native constructor:", metadata.get("minimal_constructor_without_environment"))
flows = []
for p in (Path(tempfile.gettempdir()) / "pytest-of-MINT-Minhang").glob("pytest-*/test_real_expert_collect_train_*/workflow"):
    f = p / "manifest.json"
    if f.is_file():
        flows.append((f.stat().st_mtime, p))
if flows:
    flow = max(flows, key=lambda item: item[0])[1]
    target = Path("outputs/validation/final-checks-20261225/workflow")
    if not target.exists():
        shutil.copytree(flow, target)
    print("Archived whole workflow:", flow)
