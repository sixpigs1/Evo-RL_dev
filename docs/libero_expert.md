# LIBERO expert integration

This milestone adds the isolated LIBERO worker, explicit reset and terminal
tracking for expert runs, BDDL-driven Panda skills, a LeRobot demonstration
recorder, and a LIBERO-Plus catalog and stratified runner.

## Runtime

Use a separate Python 3.10 interpreter per benchmark. The verified original
runtime uses hf-libero 0.1.3, robosuite 1.4.0 and MuJoCo 3.2.3. Its official
source revision is `8f1084e3132a39270c3a13ebe37270a43ece2a01`. Point
`LIBERO_CONFIG_PATH` at a directory with a config.yaml specifying
`benchmark_root`, `bddl_files`, `init_states`, `assets`, and `datasets`.
Use the pinned checkout's nested libero/libero directory and its corresponding
bddl_files, init_files and assets subdirectories. Point hf-libero's package
assets at that same checkout if the wheel does not include meshes.
The SHA-256 of the pinned Git archive restricted to
libero/libero/assets, libero/libero/bddl_files and libero/libero/init_files
(in that order) is
`e672e848ac0e8215e445103f05765c7c356609ac3dfadbcaacc6ef1e6c734de7`.

Plus uses its distinct `libero` namespace at upstream revision
`4976dc30028e805ff8094b55501d532c48fec182`, with robosuite 1.4.1 and MuJoCo
3.2.3. The asset ZIP dataset revision is
`dd2bd61b7d9a6fef1abc52d606e983b41886a149` and the LFS SHA-256 is
`96764a4bfbdaea98d4411598caeab235458318fe0f549611b93d1a323027b3cf`.
The official task classification SHA-256 is
`faa87cce3e3ba434da01df7c77523a391b5f2912e4774330b0aa1be5f6a999e6`.

Use `env.worker_python` and `env.worker_config_dir` to run a local simulator
worker from an Evo-RL policy process, with `env.type=libero` or
`env.type=libero_plus`. For the Plus interpreter, put the pinned source on
its module search path. Use `env.autoreset=false` for explicit terminal state
and expert access. The expert uses relative OSC_POSE on both runtimes.

## Commands

From the Evo-RL root, with the selected runtime's interpreter and
`PYTHONPATH=src MUJOCO_GL=egl`:

```sh
python examples/libero/benchmark_expert.py libero_object --acceptance
python examples/libero/record_expert.py libero_object 0 0 outputs/libero_basket_demo
python examples/libero/replay_expert.py outputs/libero_basket_demo
python examples/libero/plus_manifest.py task_classification.json outputs/libero_plus_manifest.json
python examples/libero/benchmark_plus.py outputs/libero_plus_manifest.json
```

## 4090 acceptance status

Each cell counts successful official initial states out of 10, by upstream
zero-based task index. The acceptance states are selected before tuning by
the published benchmark runner. The scope excludes LIBERO-90.

| Suite | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Spatial | 7 | 0 | 2 | 3 | 1 | 10 | 0 | 0 | 10 | 5 |
| Object | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 |
| Goal | 10 | 10 | 10 | 0 | 10 | 0 | 10 | 10 | 10 | 10 |
| LIBERO-10 | 10 | 0 | 2 | 0 | 4 | 10 | 4 | 10 | 0 | 0 |

23 of 40 tasks met the per-task 8/10 gate. Of the 400 cases, 258 succeeded.
Raw outcomes are in the 4090 worktree under outputs/libero_validation,
with the targeted ketchup rerun replacing Object task 4 in acceptance-v2.
Five RGB demonstrations (basket, bowl, drawer, stove and two objects) were
read back frame by frame with both camera streams, actions and success labels.
All replayed to official success, with maximum flattened-state error below
5e-13 from the recorded initial state.
The real subprocess smoke test verified a closed-loop expert rollout with
unchanged live state during each action query. The Menagerie and annotation
regression suite passed 67 tests in the separate MuJoCo 3.4.0 runtime.

The Plus manifest enumerates 10,030 classified variants and selects 141
nonempty strata. All classified names match the pinned Plus runtime registry,
and the official loader read the initial state files for all 141 samples.
The background-texture salad-dressing variant (official Object ID 233)
completed with both RGB cameras in 136 actions. The full stratified physics
sweep, automatic takeover experiment, and PI05 integration remain pending
the original expert gate.

## Baseline tasks below the gate

Counts show the last active expert stage for unsuccessful episodes.

| Suite and task index | Official task identifier | Failure stages |
| --- | --- | --- |
| libero_10-1 | `LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket` | `descend` × 4, `retreat` × 4, `grasp` × 1, `approach` × 1 |
| libero_10-2 | `KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it` | `grasp` × 8 |
| libero_10-3 | `KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it` | `lower_to_handle` × 4, `slide` × 3, `grip_handle` × 2, `approach_handle` × 1 |
| libero_10-4 | `LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate` | `approach` × 4, `descend` × 2 |
| libero_10-6 | `LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate` | `approach` × 6 |
| libero_10-8 | `KITCHEN_SCENE8_put_both_moka_pots_on_the_stove` | `approach` × 6, `grasp` × 2, `raise_for_transfer` × 1, `transfer` × 1 |
| libero_10-9 | `KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it` | `turn` × 5, `retreat` × 2, `clear_obstacles` × 2, `approach_handle` × 1 |
| libero_goal-3 | `open_the_top_drawer_and_put_the_bowl_inside` | `lift` × 10 |
| libero_goal-5 | `push_the_plate_to_the_front_of_the_stove` | `approach_push` × 10 |
| libero_spatial-0 | `pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate` | `approach` × 1, `clear_obstacles` × 1, `retreat` × 1 |
| libero_spatial-1 | `pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate` | `release_failed_grasp` × 3, `approach` × 3, `grasp` × 2, `retreat` × 2 |
| libero_spatial-2 | `pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate` | `retreat` × 5, `clear_obstacles` × 2, `descend` × 1 |
| libero_spatial-3 | `pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate` | `transfer` × 5, `retreat` × 1, `lift` × 1 |
| libero_spatial-4 | `pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate` | `transfer` × 6, `descend` × 2, `retreat` × 1 |
| libero_spatial-6 | `pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate` | `descend` × 4, `retreat` × 3, `release_failed_grasp` × 1, `approach` × 1, `grasp` × 1 |
| libero_spatial-7 | `pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate` | `place` × 4, `transfer` × 3, `raise_for_transfer` × 1, `grasp` × 1, `descend` × 1 |
| libero_spatial-9 | `pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate` | `retreat` × 1, `transfer` × 1, `lift` × 1, `grasp` × 1, `clear_obstacles` × 1 |

## Current-state takeover

Call `RemoteLibero.begin_expert_takeover()` after at least one step in an
explicit-reset episode. The worker uses the last executed action to initialize
the Cartesian and angular rate limits, and starts the task planner from live
object poses, grasp contacts and scene joints. The caller advances physics by
passing each returned expert action to `step`.

The fault benchmark resets to the same official state for both arms of the
comparison, then physically executes the same prefix before branching. It
compares the MuJoCo state at the branch and saves complete action traces and
stage labels when requested. The control arm continues the nominal action
sequence, which serves as a deterministic proxy for a model. Clean execution
is monitored for spurious trigger events. The benchmark records faults that
cannot be generated and includes them in the attempted-case denominator.

```sh
python examples/libero/benchmark_expert.py libero_object --acceptance
python examples/libero/benchmark_takeover.py libero_object 0 --trace-dir outputs/takeover_traces
python examples/libero/benchmark_takeover.py libero_object 0 --auto --trace-dir outputs/takeover_traces
python examples/libero/render_takeover.py outputs/takeover_traces/<episode>.npz outputs/paired.mp4
```

In the paired video, control is above expert takeover. Within each row the scene
camera is on the left and the wrist camera on the right. Each row displays the
branch time and switches its label at that frame.

## Stage 2 locked normal benchmark

The 4090 run repeated all 400 original cases with the existing suite horizons
and the original official success predicate. All 23 previously qualified tasks
met the new 9/10 gate. The remaining 17 tasks were assessed against 8/10.

| Suite | Successful initial states out of 10, ordered by task ID | Tasks at gate |
| --- | --- | ---: |
| Spatial | 7 · 0 · 6 · 3 · 1 · 10 · 0 · 0 · 10 · 5 | 2 |
| Object | 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 | 10 |
| Goal | 10 · 10 · 10 · 0 · 10 · 0 · 10 · 10 · 10 · 10 | 8 |
| LIBERO-10 | 10 · 0 · 2 · 1 · 4 · 10 · 4 · 10 · 0 · 0 | 3 |

The overall result was 263/400, including the targeted bottom-drawer rerun. Table-center bowl placement (Spatial 2)
increased from 2/10 to 6/10. Spatial 2 and the bottom-drawer compound task
(LIBERO-10 3, 1/10 after adding a horizontal closing push) remain below the prerequisite for official recovery.
Use `examples/libero/report_takeover.py` to inspect the task-by-task recovery
results under `outputs/libero_validation/stage2` as they become available.
The MuJoCo and recording regression run passed 73 tests.

### Stage 2 automatic recovery results

All 23 qualified tasks completed the deterministic fault sweep on their
locked initial states. There were 650 attempted pairs and 644 generated faults.
The simulator state at the branch matched exactly for every generated pair.

| Fault | Attempts | Control success | Expert success |
| --- | ---: | ---: | ---: |
| Stall | 230 | 177 | 223 |
| Drop | 210 | 0 | 157 |
| Out-of-range object displacement | 210 | 0 | 152 |

Six displacement attempts did not produce the required recoverable state.
Among the 230 clean runs, 90 produced an automatic alarm. Automatic triggering
therefore needs additional calibration for use across the full suite.

The basket task passed all three fault classes, with 10/10 recovery each and
zero clean alarms. The middle-drawer task recovered 10/10 stalls, compared with
0/10 for the control. Its calibrated detector produced zero alarms in 10 clean
runs. The table-center bowl and bottom-drawer compound tasks did not qualify
for formal recovery testing. The 4090 review archive contains both representative
paired videos, the per-task report, all paired result rows and the action traces
for the 644 generated automatic cases.
