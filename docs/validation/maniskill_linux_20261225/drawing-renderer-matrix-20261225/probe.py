import json, os, runpy, subprocess, sys, time
from pathlib import Path
root=Path('outputs/validation/drawing-renderer-matrix-20261225')
child=runpy.run_path('examples/experiments/probe_maniskill_drawing.py')['CHILD']
cases=[('DrawTriangle-v1','gpu',2,2,120),('DrawSVG-v1','gpu',2,2,120),('DrawTriangle-v1','none',2,2,240),('DrawSVG-v1','none',1,0,300)]
results=[]
for task,renderer,instances,reconfigures,timeout in cases:
 code=f'TASK={task!r}\nINSTANCES={instances}\nRECONFIGURES={reconfigures}\n'+child.replace('render_backend="none"',f'render_backend={renderer!r}')
 log=root/f'{task}-{renderer}.log'
 row=dict(task=task,render_backend=renderer,instances=instances,reconfigures=reconfigures,timeout_seconds=timeout)
 start=time.monotonic()
 with log.open('w') as stream:
  try:
   p=subprocess.run([sys.executable,'-X','faulthandler','-u','-c',code],stdout=stream,stderr=subprocess.STDOUT,timeout=timeout,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
   row['returncode']=p.returncode
  except subprocess.TimeoutExpired:
   row['timeout']=True
 row['seconds']=time.monotonic()-start
 results.append(row)
 (root/'results.json').write_text(json.dumps(results,indent=2)+'\n')
 print(json.dumps(row),flush=True)
