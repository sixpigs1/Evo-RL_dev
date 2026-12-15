# ShapeSorter RECAP R2 value benchmark, 2026-12-15

S5000, torch 2.9.0, torch_musa 2.9.0+0680da1, Gemma 3 270M and SigLIP SO400M, seed 1000. The three pending configurations share 224 training episodes (189202 frames), disjoint from 56 validation episodes. The dataset is read-only.

Each row uses updates 6–22, including slow steps. Throughput is global batch divided by mean logged update plus data time. GPU use is sampled with mthreads-gmi during that window. Peak allocation is the maximum across ranks in GiB. Single-card utilization has partial sampling coverage.

| Cards | Batch per rank | Variant | Samples/s | Data s | Peak GiB | GPU % | Final loss | Grad norm |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | 16 | baseline | 13.20 | .065 | 9.56 | 89.5 | 5.025 | 5.604 |
| 0–1 | 16 | baseline | 23.66 | .076 | 10.87 | 87.79 | 5.135 | 3.772 |
| 0–7 | 16 | baseline | 92.39 | .108 | 10.87 | 89.2 | 5.146 | 2.727 |
| 0–7 | 16 | CPU preprocessing trial with diagnostics | 82.04 | .142 | 10.87 | 81.34 | 5.145 | 2.738 |
| 0–7 | 32 | same trial, checkpointing on | 93.31 | .274 | 15.10 | 87.57 | 5.128 | 2.140 |
| 0–7 | 16 | diagnostics, checkpointing off, two workers | 91.05 | .086 | 49.79 | 85.78 | 5.146 | 2.726 |
| 0–7 | 16 | diagnostics, checkpointing off, four workers | 112.13 | .092 | 49.79 | 89.83 | 5.146 | 2.720 |

The recommended run uses the original Accelerate placement. A PrivateUse1 profiler trace showed kernel launch and stream synchronization accounting for 41.66% and 14.50% of self CPU time in a single profiled update. The no-checkpoint batch 32 trial was stopped before training due to projected memory pressure. The recommended configuration improved throughput by 21.4% over baseline. The initial 128 indices were distinct and 5552 sampled parameters per rank matched at completion.

Short runs scale the cosine schedule to 22 steps. The separate full schedule check gave 9.98e-8 initially, 4.99e-5 at step 499 and 1e-6 at 11832. Estimated runtime is 3.75 hours before startup, checkpoint I/O and retries. Budget 4–4.5 hours. Eight checkpoints at 4.75 GiB each plus approximately 7.4 GiB per eight-rank failure snapshot. Check free space before policy training.

The standard single-rank checkpoint resumed from 22 to 25. An isolated fault test injected a rank-zero NaN at step 3 on cards 2 and 3. Both ranks stopped before the optimizer update, wrote a complete snapshot and successfully replayed through update 5. Repeated failure stop was checked with a simulated child process. The failed batch and RNG are replayed, but subsequent shuffled batches can differ from uninterrupted training. Local SwanLab writes metrics without credentials. The dashboard extension is absent.

## Proposed launch after approval

In the yzw_explore container, use the original handoff configuration with two performance overrides. Legacy targets use episode success, duration and failure coefficient. The configured takeover cost only applies to time_takeover. Keep intervention overrides in ACP.

```bash
source /workspace/storage/runs/shape-sorter-recap-r2/env.sh
cd "$run/bench15/code"
bash tools/musa/run.sh value python tools/musa/recap_value.py \
  "$run/bench15/value.recommended.json" --devices 0,1,2,3,4,5,6,7 --port 29871
```

The recommended JSON is a copy of value.pending.json with num_workers=4, value.use_gradient_checkpointing=false and updated notes. Use 11832 steps, 1479 per save, batch 16 and one optimizer step per batch. Compare validation at 8874 and 11832. Every attempt gets separate logs, local SwanLab and output. The launcher refuses to overwrite an existing run.
