import contextlib
import importlib.util
import io
import json
import platform
import sys
import time
from pathlib import Path

repo = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location('original_benchmark', repo/'examples/mujoco/benchmark.py')
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)
rows = []
with (out/'expert_results.jsonl').open('w') as log:
    for robot in ('so101','bi_so101','piper','bi_piper'):
        for name, task in benchmark.TASKS.items():
            if not task.supports(robot): continue
            steps = 600 if name=='keyed_plug_insert' else 900 if task.stage_names else 300
            sys.argv=['benchmark.py','--robot',robot,'--task',name,'--episodes','3','--steps',str(steps)]
            buffer=io.StringIO()
            started=time.perf_counter()
            try:
                with contextlib.redirect_stdout(buffer): benchmark.main()
                row=json.loads(buffer.getvalue())
                row.update(status='completed',steps_limit=steps,wall_seconds=time.perf_counter()-started)
            except Exception as exc:
                row=dict(robot=robot,task=name,status='error',error=repr(exc))
            log.write(json.dumps(row)+'\n');log.flush();rows.append(row)
            print(json.dumps(row),flush=True)
    for robot in ('so101','bi_so101','piper','bi_piper'):
        sys.argv=['benchmark.py','--robot',robot,'--task','reach','--episodes','3','--rgb']
        buffer=io.StringIO()
        with contextlib.redirect_stdout(buffer): benchmark.main()
        row=json.loads(buffer.getvalue());row.update(status='completed',rgb=True)
        log.write(json.dumps(row)+'\n');log.flush();rows.append(row)
        print(json.dumps(row),flush=True)

from lerobot.simulation.backend import MujocoSimulation
from lerobot.simulation.config import MujocoRobotConfig,SimCamera
from PIL import Image
import numpy as np
for robot in ('so101','bi_so101','piper','bi_piper'):
    sim=MujocoSimulation(MujocoRobotConfig(embodiment=robot,task='reach',camera_views={'front':SimCamera()}))
    try:
        image=sim.observation()['front']
        assert image.shape==(240,320,3) and image.dtype==np.uint8 and image.std()>0
        Image.fromarray(image).save(out/f'{robot}_rgb.png')
    finally:sim.close()
(out/'summary.json').write_text(json.dumps(dict(platform=platform.platform(),machine=platform.machine(),rows=rows),indent=2))
