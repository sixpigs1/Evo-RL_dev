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

Call `RemoteLibero.begin_expert_takeover()` when the operator requests
intervention, after at least one step in an explicit-reset episode. The worker uses the last executed action to initialize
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

## Stage 3 failure diagnosis and operator-requested takeover

The operator decides when to switch controllers. Route the operator's request
to `RemoteLibero.begin_expert_takeover()` during an active explicit-reset
episode, then use `expert_action()` for subsequent steps. No monitor, automatic
trigger or model checkpoint is required for that control path.

```sh
python examples/libero/diagnose_expert.py libero_spatial 2 --count 4
```

This diagnostic uses development states outside the ten locked states. It logs
the target and achieved TCP position for each waypoint and the frames where
grasp contact or an official BDDL predicate changes. Four development states per
task were traced for the 17 previous failures. The table describes the first
repeatable symptom in those traces and the candidate tested against it.

| Task | Development trace and changes tried |
| --- | --- |
| Spatial 0, bowl between plate and ramekin | Fingertip contact sometimes broke during lift. Moving the pick point outward and up on the rim improved development from 2/4 to 4/4. |
| Spatial 1, bowl next to ramekin | All four failed trajectories briefly acquired the bowl. Lift and transfer stalled near surrounding geometry. Both alternate rim offsets remained at 0/4. |
| Spatial 2, bowl at table center | Failed trajectories acquired the bowl without satisfying the plate predicate. The outer and higher rim contact improved development from 1/4 to 4/4. |
| Spatial 3, bowl on cookie box | The failing development case first acquired the bowl at step 267 of 280. Alternate rim offsets regressed on development and the original was retained. |
| Spatial 4, bowl in top drawer | Fragile rim contact and large residual error persisted during extraction from the drawer. The inner rim candidate achieved 2/4 versus 1/4, limited evidence for changing this profile. |
| Spatial 6, bowl next to cookie box | Three failed development traces never acquired the bowl. Both changed rim offsets remained at 0/4. |
| Spatial 7, bowl on stove | Three failures spent attempts on approach and retreat without stable contact. The outer and higher rim improved development from 0/4 to 2/4. |
| Spatial 9, bowl on cabinet | The failing trace did not acquire the bowl before timeout. The outer rim profile achieved 4/4 compared with 3/4. |
| Goal 3, bowl into top drawer | The official open predicate stayed false after each complete opening attempt in the traced cases. The remaining steps were spent attempting to pick and place. Wrist-roll and handle-height trials remained at 0/4. |
| Goal 5, push plate to stove | Approach missed its target by about 18 cm in the first failed trace, before plate contact. An overhead route, 90° wrist yaw, and low contact inside the rim gave 3/3 in development. |
| LIBERO-10 1, cream cheese and butter into basket | The three failures acquired only one of the two objects, with transfers occasionally satisfying a predicate transiently. Centered box-grasp heights tested at 0/4. |
| LIBERO-10 2, turn stove on and place moka pot | The knob predicate could succeed while the pot failed to grasp or remain held. A centered near-lid grasp with wrist yaw retries improved development from 0/4 to 3/4. |
| LIBERO-10 3, bottom drawer and bowl | Both failed cases reached the bowl-in-drawer predicate and stalled during final front approach or closing. Changing transfer height and delaying closing gave 1/4 versus the current 2/4. |
| LIBERO-10 4, two mugs onto two plates | One failure acquired neither mug. The other acquired both at some point without completing either plate predicate. A center-and-higher mug grasp yielded 0/4. |
| LIBERO-10 6, mug on plate and pudding beside it | Failed episodes never satisfied either placement predicate. Acquisition of one object did not produce a stable lift. Centered mug targeting yielded 0/4. |
| LIBERO-10 8, two moka pots on stove | Several cases never acquired a pot. A lid grasp with separate stove targets still gave 0/4. |
| LIBERO-10 9, mug into microwave and close | Traces showed contact without placement and some approaches missing the placement waypoint. Centered mug grasp and the altered transport/closing order both yielded 0/4. |

### Stage 3 locked verification

| Suite | Successes out of ten by task ID 0–9 |
| --- | --- |
| libero_spatial | 10 · 0 · 9 · 3 · 1 · 10 · 0 · 7 · 10 · 6 |
| libero_object | 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 |
| libero_goal | 10 · 10 · 10 · 0 · 10 · 10 · 10 · 10 · 10 · 10 |
| libero_10 | 10 · 0 · 5 · 1 · 4 · 10 · 4 · 10 · 0 · 0 |

All 400 locked cases were rerun, with 290 successes. Three more tasks met
their 8/10 threshold. The 23 previously qualified tasks stayed at 10/10.
An externally requested takeover at step 25 finished four locked table-center
bowl runs after recomputing the placement alignment from the live bowl pose.
The plate-push worker smoke test also completed after an explicit request.
No automatic trigger was involved. The MuJoCo and recording suite passed 73 tests.
Raw development traces and locked outcomes are in the 4090 worktree under
`outputs/libero_validation/stage3`.

## Stage 4 grasp approach and cookware placement

Development sweeps varied the bowl rim contact, hover height and wrist yaw on
six unlocked states per task. The board and stove tasks use a lower hover and
a rotated wrist during approach. The top-drawer extraction uses an inward rim
contact, and the bowl on top of the cabinet can try a lower hover on alternating
grasp attempts. All variants use the same relative OSC controller and rate
limits. For the two moka-pot tasks, the gripper approaches a centered contact at
80% of the pot's collision bounds height with a small yaw offset. The two-pot
task places each pot to one side of the cook region center to leave room for the
other.

The upper-drawer insertion remains a separate problem from drawer extraction.
In the original opening trace the gripper contacted the **middle** handle
(`wooden_cabinet_1_g29`) and the top joint stayed at zero. A development
candidate with a tilted wrist moved the correct top joint by about 0.15 m.
Full rollouts still timed out before the bowl met the official containment
predicate, even with a shorter retreat and a pre-entry waypoint. These opening
and transfer candidates are recorded for continued development and are not used
by the expert. Microwave wrist tracking along the hinge arc also failed to
complete the development task. Raw sweep and verification logs are under
`outputs/libero_validation/stage4` on the 4090.

### Stage 4 locked verification

| Suite | Successes out of 10 by task ID 0–9 |
| --- | --- |
| libero_spatial | 10 · 5 · 9 · 10 · 7 · 10 · 0 · 10 · 10 · 7 |
| libero_object | 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 |
| libero_goal | 10 · 10 · 10 · 0 · 10 · 10 · 10 · 10 · 10 · 10 |
| libero_10 | 10 · 0 · 10 · 1 · 4 · 10 · 4 · 10 · 3 · 0 |

The full locked run succeeded on 320/400 episodes. Eleven tasks remain below
their gates. The previous qualifying tasks still qualify. MuJoCo and
recording regressions passed 73 tests. Human-requested takeover is unchanged.

## Stage 5 paired-object grasps and microwave insertion

The two-box basket task now starts each new grasp from the reset wrist
orientation, targets the box center, and withdraws vertically before moving
across to the remaining object. This addresses observed collisions with boxes
that already satisfied the basket predicate. The two-mug task detects the rim
from the repeated-height collision geoms and approaches around that rim rather
than pinching the center of the cup. The mug-and-pudding script uses the same
cup geometry with a separate centered grasp for the pudding container.

For the bowl on top of the cabinet, the expert adjusts the horizontal drop
target from the current bowl position before releasing. For the bowl next to
the cookie box, it abandons a blocked descent before closing the gripper and
tries a different approach. Both use the existing Cartesian action and rate
limits.

The microwave cavity requires entry at the front. The new path lowers from
outside the appliance and advances through the open door with the mug tilted
to clear the roof. The selected candidate reached the containment predicate in
five of six development runs, but in four of those runs the mug moved outward
during withdrawal. Extra withdrawal clearance and deeper insertion trials did
not reliably complete the compound task. The front insertion is available for
further work on release and closing; this task is still below its gate.

The top-drawer opening, transfer and grasp-order sweeps still did not complete
the task. The bottom-drawer closing approach now lifts above the open drawer and descends
from outside its footprint before pushing. This improved the locked result
from 1/10 to 7/10. Raw trials
and locked outcomes are under `outputs/libero_validation/stage5`.

### Stage 5 locked verification

| Suite | Successes out of 10 by task ID 0–9 |
| --- | --- |
| libero_spatial | 10 · 7 · 9 · 10 · 7 · 10 · 3 · 10 · 10 · 7 |
| libero_object | 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 |
| libero_goal | 10 · 10 · 10 · 0 · 10 · 10 · 10 · 10 · 10 · 10 |
| libero_10 | 10 · 8 · 10 · 7 · 10 · 10 · 10 · 10 · 3 · 0 |

The locked result is 351/400, with 32 tasks at their gates. The canonical
results combine the full suite and the targeted reruns for the changed
profiles under `outputs/libero_validation/stage5/final`. Takeover remains
operator-requested.

## Stage 6 shorter lifts, cookware clearance, and drawer re-contact

A shorter initial lift preserves the rim grasp before the longer carry for
the bowls beside the ramekin and on top of the cabinet. Bowl grasp geometry
near the cookie box uses a wider, higher acquisition point and a different
approach yaw. Above the top drawer, release alignment tracks the bowl's live
position. An alternate rim retry improved development results but regressed
on the locked set and was discarded.

Both pots now sit left-to-right on the stove. The second pot starts its
grasp from the reset wrist frame and uses its own wrist yaw. For bottom
drawer closing, the expert reads the residual joint displacement following
the first push and re-approaches the moving front at a slightly different
pitch if the official closed predicate is still false.

The open-and-fill top-drawer trace identified the nearby plate as the first
collision after opening. In one development episode it pushed the TCP about
4.6 cm off the descent waypoint. Changing the approach to the rim facing
away from the plate was insufficient. The microwave cup could be pushed
back inside after loss of containment but frequently lost containment again
as the gripper withdrew. Those exploratory variants were not merged.

### Stage 6 locked verification

| Suite | Successes out of 10 by task ID 0–9 |
| --- | --- |
| libero_spatial | 10 · 8 · 9 · 10 · 7 · 10 · 5 · 10 · 10 · 8 |
| libero_object | 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 |
| libero_goal | 10 · 10 · 10 · 0 · 10 · 10 · 10 · 10 · 10 · 10 |
| libero_10 | 10 · 8 · 10 · 8 · 10 · 10 · 10 · 10 · 10 · 0 |

The canonical matrix under `outputs/libero_validation/stage6/final`
combines the complete suite with targeted restarts for changed profiles.
It contains all 400 original locked cases. The 73 MuJoCo and recording
regressions passed. Takeover remains operator-requested.

## Stage 7 blocked rim approaches and mug-handle insertion

The bowl inside the upper drawer now exits a stalled pre-grasp waypoint
instead of completing the full motion budget at an unreachable target.
Near the cookie box, partially closing the gripper above the bowl reduces
its footprint during descent. The alternate wrist and rim points, geometric
clearance ranking, and moving the cookie box were also tested on development
states.

The nominal microwave expert now pinches the mug handle, tilts from the
handle-held pose, and inserts the cup through the front. The live contact
trace showed the earlier finger contacting the cup wall even after the jaws
opened, so retracting pulled the mug outside. The handle grasp avoids putting
the fingertips inside the bowl of the cup. Operator takeover keeps the
existing current-state path.

For opening the upper drawer and putting the bowl inside, a preliminary
push moved the neighboring plate roughly 4–5 cm in two development traces.
The fingers still contacted the plate on the next descent. Longer pushes,
parking the bowl, and approaching its far rim did not yield a qualifying
policy. The result files and contact traces are under
`outputs/libero_validation/stage7`.

### Stage 7 locked verification

| Suite | Successes out of 10 by task ID 0–9 |
| --- | --- |
| libero_spatial | 10 · 8 · 9 · 10 · 8 · 10 · 6 · 10 · 10 · 8 |
| libero_object | 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 |
| libero_goal | 10 · 10 · 10 · 0 · 10 · 10 · 10 · 10 · 10 · 10 |
| libero_10 | 10 · 8 · 10 · 8 · 10 · 10 · 10 · 10 · 10 · 7 |

The 400 locked cases yielded 372 successes and 37 qualifying tasks. The
canonical matrix under `outputs/libero_validation/stage7/final` incorporates
targeted reruns for the final cookie-box and microwave variants. The extra
door-closing margin did not improve results and was discarded. The MuJoCo
and recording regression run passed 73 tests.

## Stage 8 live hinge tracking and short rim lift

Near the cookie box, the expert uses a narrower pre-shape and lifts the rim
grasp only as high as needed to clear the surrounding objects. The two
remaining failures end during retreat and transfer.

When closing the microwave, the expert tracks the handle from the measured
hinge position during approach and starts the closing arc at the hinge
position measured after grasping. It waits to close until the official
containment predicate is satisfied. In eight locked episodes the task
completed in 345–362 steps. Both remaining failures timed out during the
descent to the moving handle.

The top-drawer placement remains below its gate. Shorter descent, a tilted
rim approach, and a narrowed approach with wrist-yaw symmetry were explored
on development states. One trial reached placement after the bowl slipped
during lift. The bowl then contacted the cabinet before it reached the
drawer. The exploratory variants are excluded from the expert.

| Suite | Successes out of 10 by task ID 0–9 |
| --- | --- |
| libero_spatial | 10 · 8 · 9 · 10 · 8 · 10 · 8 · 10 · 10 · 8 |
| libero_object | 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 |
| libero_goal | 10 · 10 · 10 · 0 · 10 · 10 · 10 · 10 · 10 · 10 |
| libero_10 | 10 · 8 · 10 · 8 · 10 · 10 · 10 · 10 · 10 · 8 |

The full rerun yielded 375 successes across the same 400 locked initial
states. Of the 40 tasks, 39 met their assigned gates. Per-episode results and
the 73 passing MuJoCo and recording regressions are under
`outputs/libero_validation/stage8`. Takeover is operator-requested.

## Final original LIBERO expert acceptance

For the upper-drawer task, the expert tracks the drawer joint through the
pull, keeps the wrist in the handle orientation while clearing the drawer,
then rotates to the bowl grasp pose. It lowers the bowl into the exposed
front of the drawer using the live site pose. Rotating the wrist too early
caused the hand to collide with the open drawer and prevented grasping the
bowl. In a separate eight-state development check, the bowl remained in
the drawer through gripper release and withdrawal after LIBERO's official
termination. The 300-step benchmark limit and termination predicate are
unchanged.

| Suite | Successes out of 10 by task ID 0–9 |
| --- | --- |
| libero_spatial | 10 · 8 · 9 · 10 · 8 · 10 · 8 · 10 · 10 · 8 |
| libero_object | 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 |
| libero_goal | 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 |
| libero_10 | 10 · 8 · 10 · 8 · 10 · 10 · 10 · 10 · 10 · 8 |

All 40 tasks meet their assigned gates. The 23 baseline qualifiers each
meet 9/10, and the other 17 tasks each meet 8/10. Of the 400 locked
episodes, 385 succeeded. Raw results are under
`outputs/libero_validation/stage8/final` on the 4090. The upper-drawer
episode in `outputs/libero_validation/stage8/top_drawer_demo` includes both
RGB streams, actions and a simulation state trace. All 291 actions and
the success label read back from the dataset. Seeded replay reached
official success with zero maximum flattened-state error. The replay
command preserves the solver history when the seeded reset already
matches the recorded initial state.

All 73 MuJoCo and recording regression tests passed. These results cover
nominal expert execution. An external operator requests any expert
takeover, and the 400-episode run measures nominal success from official
initial states.

## LIBERO-Plus robustness sweep

The frozen sample combines one variant per nonempty suite, perturbation
category, and difficulty stratum with one variant for each original task
and perturbation category. It covers 323 distinct variants, 141 difficulty
strata, and all 280 combinations of the 40 original tasks and seven
perturbation categories. Selection uses a deterministic hash of each
variant name. Each rollout uses the first official initial state and
one trial, with 30 settling steps and the Plus runner's 600-step limit
(700 for LIBERO-10).

```sh
python examples/libero/plus_manifest.py task_classification.json outputs/plus_coverage.json \
  --base-bddl-dir /path/to/original/libero/libero/bddl_files
python examples/libero/benchmark_plus.py outputs/plus_coverage.json --physics-only \
  --shards 1 --shard 0 > outputs/plus_results.jsonl
python examples/libero/report_plus.py outputs/plus_coverage.json outputs/plus_results.jsonl
```

Shards can run in separate processes with distinct output files. The
report verifies that every selected variant appears once and includes
load failures in the denominator. This is a state-feedback expert
evaluation. In physics-only mode the expert sees live poses, contacts,
and BDDL goals and skips image rendering and sensor postprocessing.
A separate RGB smoke run repeated one sampled variant per category, with
official image noise enabled. All seven reached the same outcomes at the
same step counts as their physics-only runs.

The reference expert at `0b7700a` loaded all 323 variants and succeeded in
295. The original-suite step caps would count 292 of those successes.
The 141-variant difficulty-stratified subset yielded 124 successes.

| Perturbation | Reference successes |
| --- | ---: |
| Background textures | 44 / 48 |
| Camera viewpoints | 46 / 48 |
| Language instructions | 43 / 45 |
| Light conditions | 45 / 48 |
| Objects layout | 40 / 46 |
| Robot initial states | 33 / 42 |
| Sensor noise | 44 / 46 |

The upper-drawer placement expert was using an exact original task name,
which sent Plus variants to the generic planner. Enabling the dedicated
plan and approaching the rim from the side with more clearance yielded
9/10 on its frozen Plus cases, up from 0/10. The remaining case reached
the drawer and failed the containment predicate during placement. Raw
results, variant manifests, and per-task and per-difficulty summaries are
under `outputs/libero_validation/plus-robustness` on the 4090.

The optimized experts loaded all 323 variants and completed **309/323**
(95.7%). The difficulty-stratified subset improved to **135/141** (95.7%).
Every original task completed at least one Plus variant. Results combine
the full sweep with paired reruns of the tasks affected by subsequent
changes, using the same manifest and initial states.

| Perturbation | Optimized successes |
| --- | ---: |
| Background textures | 47 / 48 |
| Camera viewpoints | 47 / 48 |
| Language instructions | 44 / 45 |
| Light conditions | 47 / 48 |
| Objects layout | 41 / 46 |
| Robot initial states | 38 / 42 |
| Sensor noise | 45 / 46 |

The robot-initial-state group gained five successes by targeting the
standard Panda tabletop grasp frame from a perturbed wrist pose. This
applies to nominal tabletop placement policies. The arm follows the
ordinary bounded Cartesian actions to reach that frame. All previously
successful variants in this group still passed on the same 42 cases.

## Original LIBERO 90% gate

The original benchmark reuses the 400 locked official initial states,
the original time limits, and the official success predicates.

| Suite | Successes out of 10 by task ID 0–9 |
| --- | --- |
| libero_spatial | 10 · 10 · 9 · 10 · 10 · 10 · 9 · 10 · 10 · 9 |
| libero_object | 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 |
| libero_goal | 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 · 10 |
| libero_10 | 10 · 9 · 10 · 8 · 10 · 10 · 10 · 10 · 10 · 10 |

The combined run succeeded on 394/400 episodes, with 39 of 40 tasks at
9/10 or better. The bottom-drawer compound task is the remaining
exception. Its failed episodes stall during closure. Traces show the
tilted bowl contacting the cabinet shelf while the drawer is pushed.
The accepted changes improve rim acquisition and extraction, overlap
cookie-box bowl alignment with descent, slide the crowded cream-cheese
package into a clear pinch location after a blocked descent, and retain
the pinch during microwave closure by rotating the wrist with the door.
The 4090 raw results are under `outputs/libero_validation/target-90/final`.

### Full-catalog state-expert evaluation

Use the exact pinned Plus runtime and official classification when building
the full manifest and its state cache. The cache contains the first official
state and task metadata for each manifest entry. The cached launcher uses the
same environment, seeded reset, control actions, and success predicate as the
regular launcher. A 28-variant comparison across all seven categories
matched success, step count, and final expert stage in every case.

```sh
python examples/libero/plus_manifest.py task_classification.json outputs/plus_full.json \
  --base-bddl-dir /path/to/original/libero/libero/bddl_files --all-variants
python examples/libero/plus_state_cache.py outputs/plus_full.json outputs/plus_states.npz
python examples/libero/benchmark_plus_state.py outputs/plus_full.json --physics-only \
  --state-cache outputs/plus_states.npz --shards 12 --shard 0 > outputs/plus_full_0.jsonl
python examples/libero/report_plus.py outputs/plus_full.json outputs/plus_full_*.jsonl
```

Run each of the 12 shard indices once with a distinct output file. Adjust
parallelism to the machine's available memory. Full acceptance evaluates
the seven category rates individually, with one official trial per variant.
The state expert uses simulator geometry and contacts. Pixel perturbations
do not enter its action calculation in physics-only mode.

### Robot initial-state category

The Robot Initial States category covers all 1,550 official variants.
The reference at `3f6255d` completed 1,352 (87.2%). Paired reruns of the
298 variants in the eight affected tasks and the reference results for
the other 1,252 yield 1,420/1,550 (91.6%). Both runs use the same official
initial states, step caps, and success predicates.

| Task or task group | Reference | Optimized |
| --- | ---: | ---: |
| Move the bowl next to the cookie box onto the plate | 19 / 27 | 25 / 27 |
| Put the bowl on the plate or stove | 65 / 75 | 75 / 75 |
| Push the plate to the front of the stove | 24 / 40 | 40 / 40 |
| Open the middle drawer | 25 / 43 | 32 / 43 |
| Put both moka pots on the stove | 15 / 34 | 34 / 34 |
| Put the wine bottle on the rack or cabinet | 69 / 79 | 79 / 79 |

The expert aligns the grasp or push with the Panda tool frame, waits for
wrist alignment on cookie-box approaches, uses the live knob position
when retrying the second moka pot, and clears the cabinet before trying
the opposite wrist orientation on middle-drawer retries. The new
initial-pose adjustments are scoped to the relevant Plus tasks during
ordinary expert execution. Explicit handoff continues to start from
the supplied action and current simulator state.

The paired comparison found 69 newly successful variants and one
regression. In the Spatial cookie-box task, official variant 474 now
fails during grasp. The largest remaining groups of Robot failures are
placing a bowl in the upper drawer (34), placing a bowl in the lower
drawer and closing it (24), and putting a mug in the microwave and
closing it (15).

On the 4090, `outputs/libero_validation/plus-robustness` contains
`full-repro-manifest.json`, the complete Robot reference
`robot-baseline-final.jsonl`, the paired Robot report input
`robot-final-report-rows.jsonl`, and the separate full sweep for the
other categories in `nonrobot-full-run/`. The six other category
rates require their own full coverage before they can be accepted.

### 4090rog low-performing variant review

The completed reference catalog contains 10,030 distinct official variants.
The Robot category uses the paired result above. The remaining reference
results use the full non-Robot sweep.

| Perturbation | Reference | After 4090rog updates |
| --- | ---: | ---: |
| Background Textures | 1056 / 1076 | 1076 / 1076 |
| Camera Viewpoints | 1557 / 1599 | 1599 / 1599 |
| Language Instructions | 1491 / 1537 | 1537 / 1537 |
| Light Conditions | 1111 / 1142 | 1142 / 1142 |
| Objects Layout | 1365 / 1525 | 1368 / 1525 |
| Robot Initial States | 1420 / 1550 | 1443 / 1550 |
| Sensor Noise | 1567 / 1601 | 1601 / 1601 |

The camera, language, light, background, and noise variants of the
cookie-box bowl task share an official first physical state. The reference
expert timed out in approach on all 173. The revised expert approaches the
near rim with a tilted wrist and lifts after detecting a grasp. All 173
passed in 118 actions on 4090rog using the official state and success
predicate. Five additional RGB rollouts reproduced the same successes.
The table substitutes the affected cohorts into the reference catalog
and uses the reference result for the other variants. The variant
selector confines this change to the five listed perturbation families of
that task. The physics-only sweep evaluates a state-feedback expert.

Upper-drawer placement under Robot Initial States improved from 11/45
to 24/45 with no regressions. The expert retries a missed handle, and
lifts and realigns a held bowl if it catches the lip and begins closing
the drawer. The microwave task improved from 27/42 to 37/42 in Robot
Initial States and from 35/39 to 38/39 in Objects Layout, both with no
regressions. It uses door opening, cup height, and grip state to choose
a path around the oven lip and door. A 20-case check after integration
matched success, step counts, and final stage from the paired reruns.
The combined catalog counts 9,766 successes out of 10,030. Objects
Layout is still below the 90% category gate.

In Original LIBERO, the bottom-drawer compound task improved from 8/10
to 10/10 in a rerun of the original locked states. A level wrist and a
near-side rim grasp reduce the bowl tilt before placement. The locked
states were used during development, so an additional paired validation
excluded all 12 states seen during tuning. Across those 38 official
states, success rose from 17/38 to 32/38, with 17 gains and two
regressions (state indices 7 and 13). Both sets used the same order,
per-state seeds, step cap, and official predicates. The changed run
and the other 39 tasks' reference results total 396/400 on the locked
matrix.

Raw 4090rog results and the catalog comparison script are in
`outputs/libero_runtime/expert-optimization`. The previous 4090 results
used to reconstruct the comparison are under `outputs/libero_runtime`.

### 4090rog drawer perturbation follow-up

The lower-drawer task reuses the level-wrist rim grasp for the 23
Objects Layout variants and 44 Robot Initial States variants. The two
cohorts improved from 6/23 and 20/44 to 23/23 and 44/44, respectively.
The upper-drawer task routes around the open drawer before reaching a
bowl relocated to the far side of the table. Its Objects Layout cohort
improved from 29/45 to 35/45. All 112 cases were paired against the
previous catalog, with 47 newly successful and no observed regressions.

The original top- and bottom-drawer tasks both scored 10/10 on their
locked states. On the merge, 16 sampled Plus cases matched success,
step count and final stage, and three additional RGB episodes passed.
Use the `*-drawer-*-v2.jsonl` files in
`outputs/libero_runtime/expert-optimization` to reproduce the catalog
update. Additional failure traces are under
`outputs/libero_runtime/upper-next` on 4090rog.

For the upper drawer's Robot Initial States cohort, using the standard
Panda frame to recover the handle approach improved 24/45 to 28/45
with no regressions when paired with two guards. The expert uses the
calibrated wrist to pick up the bowl when the drawer is fully extended,
and corrects the descent sooner when the drawer is already narrow.
Using the standard frame throughout reached 30/45 but regressed two
previously successful cases, so the guarded version was selected.

With the 157 affected variants replaced in the previous catalog, Plus
now has 9,817 successes across 10,030 official variants. The 51 net
gains bring Objects Layout to 1,391/1,525 and Robot Initial States to
1,471/1,550. All seven categories meet the 90% gate. Seventeen upper
drawer Robot Initial States variants and ten upper drawer layout
variants still fail.

### Displaced bowl grasps

A shared oblique rim grasp uses the vector from the bowl to the Panda
base to choose an approach side. It estimates the contact point from
the live bowl geometry, tries nearby approach headings if blocked,
and verifies grip after lifting. The ordinary grasp remains available
if the oblique attempts fail.

| Objects Layout task | Previous | Oblique rim |
| --- | ---: | ---: |
| Put the bowl on the plate | 26 / 44 | 34 / 44 |
| Put the bowl on the stove | 11 / 28 | 23 / 28 |
| Put the bowl on top of the cabinet | 16 / 34 | 29 / 34 |

All 106 variants were paired, with 33 gains and no regressions.
Substituting this cohort into the previous catalog gives
9,850/10,030 overall and 1,424/1,525 for Objects Layout. The raw
cohort is in `outputs/libero_runtime/expert-optimization/oblique-bowl-layout.jsonl`.

### Retry after loss of grip or wrist misalignment

Carton grasps now retry using the box's live axes after two unsuccessful
ordinary attempts under a perturbed robot start. Four tasks that manipulate
cream cheese were tested across their 160 Robot Initial States variants.
Success rose from 152/160 to 156/160, with no paired regressions. The
bowl task improved from 43/47 to 46/47. Selecting a new grasp before the
ordinary approach had caused regressions, so retries now use the
observed failure.

For the middle drawer, the approaching wrist settles at the handle hover
point before descending. This improved 32/43 to 33/43 with no paired
regressions. Four integrated spot checks matched success, step count
and final stage. Wider opening offsets tested on the same failures did
not help.

Substituting these two cohorts gives 9,855/10,030 successes overall.
Robot Initial States is 1,476/1,550 and Objects Layout is 1,424/1,525.
The cumulative results use the full reference catalog and the paired
reruns of affected cohorts.

### Wrist alignment and collision-box pinch

Failure diagnostics captured the end-effector position and orientation
residuals for all 175 remaining Plus failures from the prior round.
We retained the wrist-settling behavior for bowls moved on the stove
scene. That cohort improved from 32/34 to 34/34. Applying the same
settling rule to several other tasks changed some previously successful
contact trajectories, so those configurations keep their prior behavior.

The book grasp now reads the thinnest axis of the book's collision box,
aligns the jaws with the thin faces, and checks retention after lifting.
It improved the book task from 29/34 to 34/34 under Robot Initial States
and from 41/48 to 42/48 under Objects Layout.

The same wrist alignment improved three Robot Initial States cohorts.
Picking the bowl next to the cookie box rose from 25/27 to 26/27.
Picking the bowl on the wooden cabinet rose from 36/42 to 39/42.
Opening the upper drawer and placing the bowl inside rose from 28/45
to 29/45. These cohorts had no paired regressions.

The six cohorts add thirteen successes across 230 variants. With other
catalog results carried forward, the total is 9,868/10,030, including
1,427/1,525 for Objects Layout and 1,486/1,550 for Robot Initial States.

The same wrist check qualified on three more Objects Layout cohorts.
Using it before both oblique and ordinary bowl approaches improved
stove placement from 23/28 to 24/28. Grasp retries in the stove and
moka-pot compound task improved from 23/26 to 24/26. The mug and
pudding compound task improved from 21/22 to 22/22. All 76 episodes
were rerun on the integrated code with no paired regressions.
This raises the catalog total to 9,871/10,030 and Objects Layout
to 1,430/1,525. The paired rows are in
`outputs/libero_runtime/expert-optimization/settle-compound-layout.jsonl`.

### Reachability-guided rim grasp

The rim planner ranks grasp poses on a separate MuJoCo data object
using joint limits and pose residuals. It switches from the nominal
approach only when that approach has a large residual and a candidate
substantially improves it. The live controller still executes all
grasp and placement motions. A check on the three newly successful
episodes verified that planning leaves live position, velocity,
actuation, controls and time unchanged.

The integrated planner was paired on 106 layout variants. Bowl
placement improved from 34/44 to 35/44 on the plate, 24/28 to 25/28
on the stove, and 29/34 to 30/34 on the cabinet, with no regressions.
Using the kinematic candidates without this gate introduced
regressions and was discarded. The upper-drawer candidate also
introduced a regression during transport and was left unchanged.
The updated catalog is 9,874/10,030, with Objects Layout at 1,433/1,525.
Raw results are in
`outputs/libero_runtime/expert-optimization/reachable-bowl-rim-layout.jsonl`.

### Original LIBERO locked matrix

The full 4090rog reference run at `d007513` reproduced 396/400 on the
locked original states. The four failures were the table-center,
cookie-box and cabinet bowl tasks, and the dual-carton basket task.
The three bowl tasks now reuse the geometry-based rim grasp. The
dual-carton task ends an approach when the position error remains over
5 cm and stops improving, leaving time for a different grasp attempt.

All four updated tasks reproduced 10/10 through the ordinary original
benchmark command. Substituting the 40 rerun rows into the full
reference matrix gives 400/400. The three bowl tasks also improved
from 103/120 to 120/120 across their other official states in a
separate paired run. These are the four original suites covered by
this project. LIBERO-Plus has its own catalog and success count.

A subsequent end-to-end run with the updated original planner confirmed
all 400 locked episodes. On the dual-carton task's 40 additional
official states, the result was 31/40 before and after the change,
with one newly successful state and one regression.

### Reuse across spatial and object layout variants

The rim grasp qualified for both cabinet and cookie-box bowl pickups
under layout and robot-start perturbations. It improved the
cookie-box task from 25/32 to 31/32 in Objects Layout and from 26/27
to 27/27 in Robot Initial States. The cabinet bowl task reached
43/43 in Objects Layout and 42/42 in Robot Initial States, from
39/43 and 39/42. The blocked-approach guard also improved the
pudding and tomato-sauce basket tasks from 35/38 to 36/38 and from
47/48 to 48/48, respectively.

The six complete cohorts cover 230 variants. Substituting the paired
results into the previous catalog adds 16 successes and no losses.
Plus now stands at 9,890/10,030, with 1,445/1,525 in Objects Layout
and 1,490/1,550 in Robot Initial States.

### Distant receiving bowls

For carton-to-bowl placement, the expert checks the receiving bowl's
distance from the robot base. When the bowl is within rim-grasp range
but far from the normal placement workspace, it grasps the rim, brings
the bowl closer, and sets it down before retrieving the carton. The
motion uses the live bowl position and the official success predicate.

On 4090rog, all 43 carton-to-bowl Objects Layout variants were rerun
against the previous results. Success improved from 25/43 to 36/43,
with 11 gains and zero regressions. Substituting the paired results
gives 9,901/10,030 overall and 1,456/1,525 for Objects Layout.
The run is saved in
`outputs/libero_runtime/expert-optimization/reposition-container-layout.jsonl`.

### Wrist symmetry after opening the top drawer

In 13 of the 16 previously failing robot-start cases, at least one arm
joint ended the first bowl hover within 0.025 rad of a joint limit.
The gripper can rotate by half a turn around its approach axis without
changing the pinch line. The expert now chooses the equivalent wrist
pose that needs less rotation from the measured arm posture when that
saves at least 0.20 rad.

The integrated planner reached 34/45 on this robot-start cohort, from
29/45, with five gains and zero regressions. Substituting the paired
results gives 9,906/10,030 overall and 1,495/1,550 in Robot Initial
States. Results are saved in
`outputs/libero_runtime/expert-optimization/upper-drawer-symmetric-wrist.jsonl`.

### Reusing wrist symmetry for the middle drawer handle

The first middle-drawer handle approach now shares the measured-posture
wrist selection used for the upper-drawer bowl grasp. The middle-drawer
robot-start cohort improved from 33/43 to 43/43 without regressions.
The same integrated run reproduced 34/45 on the upper-drawer cohort.
Substituting the new middle-drawer rows gives 9,916/10,030 overall and
1,505/1,550 in Robot Initial States. Results are saved in
`outputs/libero_runtime/expert-optimization/middle-drawer-symmetric-wrist.jsonl`.

The middle-drawer wrist rule now applies to the opening approach across
the original task and all seven Plus perturbation categories. In the
integrated run, all 10 locked original states passed and the 268 Plus
variants reached 264/268. Objects Layout improved from 39/44 to 40/44
with no regressions across the complete task catalog. Substituting the
paired rows gives 9,917/10,030 overall. The Plus rows are saved in
`outputs/libero_runtime/expert-optimization/middle-drawer-all-symmetric-wrist.jsonl`.

### Physics previews for the upper drawer wrist

A seeded upper-drawer robot-start reset can create two independent
headless replicas. The state expert previews the two parallel-jaw
handle orientations through the first bowl descent and keeps the
trajectory with the lower TCP position error. The live episode stays
at its initial state during preview. It executes the chosen trajectory
through normal actions and uses the official success predicate.
Resets without a reproducible initial state and manual takeover retain
the ordinary expert path.

The integrated 4090rog run reached 42/45 from 34/45 with eight gains
and zero regressions. Both choices also passed one RGB smoke case.
In a separate paired diagnostic the position, velocity and control
vectors matched exactly at reset and at the selected bowl descent
in all 45 episodes. Median planning overhead was 6.8 seconds with
six concurrent benchmark shards. Substituting the paired results
gives 9,925/10,030 overall and 1,513/1,550 in Robot Initial States.
The integrated rows are saved in
`outputs/libero_runtime/expert-optimization/upper-drawer-shadow-wrist.jsonl`.

For moved bowls, the planner uses the same replica mechanism to compare
rim approaches. It keeps the original path when it can carry the bowl
to the drawer, and otherwise tries a different bearing or a lower,
offset hover. The preview stops once the bowl is held and the gripper
reaches the pre-insertion waypoint. Placement and official success are
evaluated in the live episode.

The integrated run improved Objects Layout from 35/45 to 39/45 with
no losses and reproduced 42/45 on Robot Initial States. Substituting
the layout rows gives 9,929/10,030 overall and 1,460/1,525 in Objects
Layout. The layout rows are saved in
`outputs/libero_runtime/expert-optimization/upper-drawer-shadow-layout.jsonl`.

### Bowl-to-plate carry previews

For displaced bowls in the tabletop bowl-to-plate task, the expert
retains the nominal rim grasp when a seeded replica can keep hold of
the bowl and reach the transfer waypoint. Otherwise it tries a lower
hover, a symmetric wrist pose, and a wider approach. Checking the
initial grasp alone recovered none of the remaining cases. Checking
the completed carry recovered four. The placement and official
predicate still run in the live episode.

The integrated rollout improved from 35/44 to 39/44 across all
Objects Layout variants of this task with no regressions. Two robot
starts and two layouts of the upper-drawer task also passed through
the shared preview helper. Substituting the paired bowl-to-plate
rows gives 9,933/10,030 overall and 1,464/1,525 in Objects Layout.
The raw rows are in
`outputs/libero_runtime/expert-optimization/plate-bowl-shadow-layout.jsonl`.

The tabletop bowl-to-cabinet task now shares the carry preview for
robot-start and object-layout variations. When the standard grasp
cannot reach the transfer waypoint with the bowl, the preview can
try the same oblique rim approaches used for the tabletop plate.
The integrated 4090rog run improved Robot Initial States from 35/43
to 43/43. Objects Layout reproduced 30/34. All 77 variants were
paired against their prior results, with eight gains and no losses.
The catalog now stands at 9,941/10,030 overall and 1,521/1,550 in
Robot Initial States. The raw rows are in
`outputs/libero_runtime/expert-optimization/cabinet-bowl-shadow-carry.jsonl`.

### Book pickup and carry previews

For upright books, the shared carry preview tries a lower hover and
a higher pinch point if the nominal approach cannot bring the book
to the caddy while maintaining the grasp. The preview uses the live
object geometry and transfer error. The live episode executes the
selected path and checks the official placement predicate.

On 4090rog, all 82 book layout and robot-start variants were rerun.
Objects Layout improved from 42/48 to 44/48 and Robot Initial States
remained at 34/34. There were no regressions. The shared bowl and
drawer preview paths also passed three smoke cases. Substituting the
paired rows gives 9,943/10,030 overall and 1,466/1,525 in Objects Layout.
The raw rows are in
`outputs/libero_runtime/expert-optimization/book-shadow-carry.jsonl`.

### Moka pot carry previews

The stove-and-moka expert previews the standard lid pinch and then
tries a symmetric wrist, the modeled knob center, and a lower hover
over the knob if required. It chooses the first candidate that
retains the pot at the transfer waypoint. Stove operation, placement
and success are executed and evaluated in the live episode.

All 44 robot-start variants passed in the integrated 4090rog run,
from 38/44 with six gains and no losses. The paired catalog stands
at 9,949/10,030 overall and 1,527/1,550 in Robot Initial States.
The result rows are in
`outputs/libero_runtime/expert-optimization/moka-shadow-carry.jsonl`.

### Microwave mug entry previews

The expert retains the usual handle approach if the headless preview
can place the mug in the cavity and withdraw the gripper. It can try
a steeper handle and insertion orientation when that approach fails.
The live episode still executes the door closure and evaluates the
official compound goal.

Across all 42 robot-start variants of the microwave mug task,
success improved from 37/42 to 38/42 without regressions. The paired
catalog now has 9,950/10,030 successes and 1,528/1,550 in Robot
Initial States. Results are in
`outputs/libero_runtime/expert-optimization/microwave-mug-shadow-entry.jsonl`.

### Repositioning difficult receiving bowls

When a movable receiving bowl needs to be moved into reach, the
expert can preview a lateral route away from the carton or a staged
pull toward the base with a wrist change. The original route remains
the first candidate. The preview checks whether the carton is held
and centered over the receiving bowl before release. The live
episode performs the release and evaluates the official goal.

The integrated 4090rog run improved the carton-to-bowl Objects
Layout cohort from 36/43 to 38/43 with no regressions. The ten
locked original carton-to-bowl episodes also passed. Replacing the
paired layout rows gives 9,952/10,030 overall and 1,468/1,525 in
Objects Layout. Raw results are in
`outputs/libero_runtime/expert-optimization/carton-bowl-shadow-relocation.jsonl`.

The upper-drawer robot-start preview also scores the shortfall
against the planner's existing drawer-opening target. A clean bowl
approach can leave insufficient room to insert the bowl when the
drawer has barely moved. Including the measured opening improved
the integrated robot-start cohort from 42/45 to 43/45 without
regressions. The paired catalog stands at 9,953/10,030, including
1,529/1,550 in Robot Initial States. Raw results are in
`outputs/libero_runtime/expert-optimization/upper-drawer-opening-preview.jsonl`.

### Milk carton and fixed drawer obstructions

For the milk-to-basket robot-start cohort, the carry preview now
checks where the milk lands after release. The alternate grasp
aligns the gripper with the carton faces. The integrated run reached
40/40 from 37/40 without regressions. Substituting the paired results
gives 9,956/10,030 overall and 1,532/1,550 in Robot Initial States.
The result rows are in
`outputs/libero_runtime/expert-optimization/milk-shadow-release.jsonl`.

The four remaining middle-drawer layout failures have a fixed wine
rack crossing the drawer's slide path. The compiled MuJoCo model
has no root joints on the cabinet or rack. A 600-point slide sweep
in independent physics data found 7.4 to 37.9 mm of maximum
drawer-to-rack penetration along the way to the official opening
range. Changes to the wrist, handle approach and pull retry did
not remove the obstruction. These rows remain failures under the
official scene and success predicate. Diagnostic records are in
`outputs/libero_runtime/remaining/middle-fixture-sweep.jsonl`.

### Dual-carton order and grasp previews

The dual-carton expert previews the usual order, the reverse order,
and a face-aligned grasp. The live task uses the first path whose
preview leaves both cartons in the basket and out of the gripper.
This preserves the normal action stream and official task evaluation.

The integrated run improved all 35 Plus robot-start variants from
32/35 to 35/35, with no regressions. On original LIBERO, the ten
locked episodes stayed at 10/10 and the other 40 official states
improved from 31/40 to 39/40 without regressions. The resulting
Plus catalog is 9,959/10,030 overall and 1,535/1,550 in Robot
Initial States. The Plus rows are in
`outputs/libero_runtime/expert-optimization/dual-carton-shadow-order.jsonl`.

### Bowl pickup from the stove and drawer

The stove and top-drawer bowl pickup tasks reuse the rim grasp
profiles, the tabletop wrist pose, and the near-rim grasp. Their
preview checks that the bowl reaches the plate and is released
before choosing a grasp. Stopping at the transfer waypoint alone
would miss failures in the final placement.

On 4090rog, the robot-start cohorts improved from 40/43 to 43/43
for the stove and from 37/40 to 40/40 for the drawer, with no
regressions among the 83 variants. Substituting the paired results
gives 9,965/10,030 overall and 1,541/1,550 in Robot Initial
States. The rows are in
`outputs/libero_runtime/expert-optimization/constrained-bowl-shadow-release.jsonl`.

The tabletop bowl-to-plate layout cohort also benefits from checking
the release. It improved from 39/44 to 40/44 without regressions.
The cabinet and stove layout experiments reproduced their previous
counts and retain their previous paths.

Order preview is now reused for pairs sharing a basket and for the
mug-and-pudding task. The soup-and-tomato-sauce task improved from
40/41 to 41/41 and the mug-and-pudding task from 41/42 to 42/42.
Two other basket-pair cohorts reproduced all 74 successes. These
paired changes give 9,968/10,030 overall. The results are in
`outputs/libero_runtime/expert-optimization/plate-bowl-shadow-release.jsonl`
and `outputs/libero_runtime/expert-optimization/compound-object-shadow-order.jsonl`.

### Object-axis grasps for wine and pudding

Wine-bottle rack placement and pudding basket placement can now use
the same two perpendicular object-frame pinch approaches previously
used for cartons. The expert retains the standard grasp when its
preview places and releases the object at the target.

The integrated Objects Layout runs improved wine from 47/49 to
48/49 and pudding from 36/38 to 37/38. Neither cohort regressed.
The cream-cheese-to-basket experiment reproduced 26/27 and retains
its prior path. The paired catalog is 9,970/10,030 overall and
1,471/1,525 in Objects Layout. The changed rows are in
`outputs/libero_runtime/expert-optimization/wine-pudding-shadow-grasp.jsonl`.

### Dual moka pot spacing

For moved dual-moka layouts, the preview can reverse the placement
order, use a low lid-knob grasp, or increase the spacing across the
stove. It retains a nominal rollout that reaches the environment's
success termination, including early success when the second pot
is still in fingertip contact. The live episode executes the
selected actions and evaluates the same official predicate.

The 25 dual-moka Objects Layout variants improved from 22/25 to
24/25 without regressions. The two unsuccessful single-pot layouts
did not improve in the grasp trials and retain the existing path.
The paired catalog now stands at 9,972/10,030 overall and
1,473/1,525 in Objects Layout. Results are in
`outputs/libero_runtime/expert-optimization/dual-moka-shadow-spacing.jsonl`.

### Plate pushing with feedback

If the normal route fails in a seeded plate-layout preview, the
expert tries a tilted wrist and short forward strokes. Each stroke
tracks the plate's measured displacement. When the plate stops
advancing, the gripper withdraws and finds the rim again. The live
episode executes the chosen motion and evaluates the official goal.

All 46 Objects Layout variants were paired on 4090rog. Success
improved from 36/46 to 39/46 with no regressions. The paired
catalog is 9,975/10,030 overall and 1,476/1,525 in Objects Layout.
The result rows are in
`outputs/libero_runtime/expert-optimization/plate-short-stroke-push.jsonl`.

The short-stroke preview also tries a lower contact farther inside
the rim when the previous paths fail. This improved plate Objects
Layout from 39/46 to 41/46 without regressions. Two prototype
detours around the cabinet did not recover any remaining layout.
The paired catalog now stands at 9,977/10,030 overall and
1,478/1,525 in Objects Layout. Raw rows are in
`outputs/libero_runtime/expert-optimization/plate-inner-stroke-push.jsonl`.

For a far bowl, the upper-drawer planner can also stage it closer
before operating the drawer handle. The arm physically grasps,
moves and sets down the bowl, then opens the drawer and completes
the ordinary insertion. The 45 layout variants improved from
39/45 to 40/45 without regressions. The paired catalog stands at
9,978/10,030, with 1,480/1,525 in Objects Layout. Raw rows are in
`outputs/libero_runtime/expert-optimization/upper-drawer-stage-bowl.jsonl`.

The microwave mug preview now evaluates door closure as well as
insertion. When the nominal and steeper paths fail, the arm can
lift in its measured wrist orientation before rotating and
approaching the mug handle. The independent preview uses the same
environment termination as the live episode.

The integrated robot-start cohort improved from 38/42 to 41/42
with no regressions, giving 9,981/10,030 overall and 1,546/1,550
in Robot Initial States after substituting the paired rows.
Results are in
`outputs/libero_runtime/expert-optimization/microwave-mug-shadow-clearance.jsonl`.

For cream-cheese placement into a bowl that needs relocation,
the planner scores the complete preview using the environment's
success predicate. A carton aligned above the rim is an intermediate
state. The same rollout selected a previously available clearance
path and improved the 43 layout variants from 38/43 to 39/43.
The 47 robot starts held at 46/47. After replacing these paired
rows, the Plus catalog stands at 9,982/10,030 overall, with
1,481/1,525 in Objects Layout. Raw rows are in
`outputs/libero_runtime/expert-optimization/carton-bowl-full-preview.jsonl`.

The carton preview also covers perturbed robot starts where the bowl
is already within reach. It can pinch along the carton axes, then use
measured carton and rim positions to align and lower it over the bowl.
The arm checks that the carton remains held during alignment and
descent. The official success signal selects the candidate path.

The 47 robot starts improved from 46/47 to 47/47. The 43 layout
variants held at 39/43, and all ten locked original states passed.
After replacing the paired rows, the Plus catalog stands at
9,983/10,030 overall and 1,547/1,550 in Robot Initial States.
Raw Plus rows are in
`outputs/libero_runtime/expert-optimization/carton-bowl-axis-entry.jsonl`.

The book-to-caddy planner can preview a short lateral stroke to
clear a nearby movable obstacle from the book approach. The stroke
uses the relative object centers and the obstacle's collision bounds,
then the planner attempts the existing book grasp and placement.
The preview scores the official success signal.

The 48 layout variants improved from 44/48 to 46/48. All 34
robot starts and all ten locked original episodes passed.
After replacing the paired rows, the Plus catalog stands at
9,985/10,030 overall and 1,483/1,525 in Objects Layout.
Raw Plus rows are in
`outputs/libero_runtime/expert-optimization/book-neighbor-clearance.jsonl`.

The cabinet bowl planner can rank symmetric and wide rim approaches
using contacts in a separate MuJoCo state. The ranking penalizes
penetration into the table or neighboring objects and allows contact
with the target bowl. A separate candidate can pull the bowl closer
using its inner wall before retrying a rim grasp. The planner previews
the full trajectory and uses the official success signal.

The Plus layout cohort improved from 30/34 to 32/34, all 43
robot starts passed, and all ten original locked states passed.
The two recovered layouts also passed with RGB rendering enabled.
After replacing the paired rows, the Plus catalog stands at
9,987/10,030 overall and 1,485/1,525 in Objects Layout.
Raw Plus rows are in
`outputs/libero_runtime/expert-optimization/cabinet-bowl-collision-ranking.jsonl`.

For bowls displaced near plate or stove obstacles, the planner
can score alternate pull directions against the nearby collision
bounds. It can pull on the inner wall, then use the existing rim
grasp and place skills. The selected candidate must satisfy the
official success predicate in the full preview.

The stove layout cohort improved from 25/28 to 26/28. The plate
layouts held at 40/44 and the 75 robot starts all passed. All twenty
locked original states for the two tasks passed. Substituting these
paired rows gives 9,988/10,030 overall and 1,486/1,525 in
Objects Layout. Raw rows are in
`outputs/libero_runtime/expert-optimization/bowl-surface-clearance-pull.jsonl`.

The rack expert can pinch the body of a horizontal bottle using the
axis of its largest collision geometry. It then aligns the bottle with
the rack using the live object reference and collision center. For this
candidate, the isolated preview requires the official success signal
with the bottle released and checks that it persists after settling.
The live environment retains the official termination behavior.

Wine-rack layout variants improved from 48/49 to 49/49. All 39 robot
starts and ten original locked states passed. The recovered layout
also passed with RGB rendering and remained successful after release
and 80 additional control steps in a diagnostic rollout. Replacing
the paired rows gives 9,989/10,030 overall and 1,487/1,525 in Objects
Layout. Raw rows are in
`outputs/libero_runtime/expert-optimization/wine-rack-stable-release.jsonl`.

A carton can satisfy the official bowl predicate while still held.
The expert now also previews a tilted entry that keeps the long
axis closer to vertical and tracks the carton over the rim. The
candidate must release the carton and retain success after settling
in the isolated simulator. The official live termination is unchanged.

All 47 Plus robot starts and 39 of 43 layouts passed, with no change
in official outcomes across the 90 paired cases. The previously
transient layout success remained successful with RGB enabled after
release and 80 extra diagnostic steps. All ten original locked states
passed. Raw Plus rows are in
`outputs/libero_runtime/expert-optimization/carton-bowl-stable-release.jsonl`.

For the top-drawer bowl task, the expert now tries a mirrored handle
wrist and a live bowl-rim regrasp when the original path fails in the
planning simulator. The alternative must pass official success after
release and settling before it is selected. It uses the live cabinet
and bowl poses and shares the existing action limits and smoothing.

The 45 Plus Robot Initial States for this task went from 43 to 44
successes with no regression. The recovered case also passed with
RGB enabled and remained successful after release and 80 additional
diagnostic steps. All 10 locked original states passed. Replacing the
paired rows gives 9,990/10,030 overall and 1,548/1,550 in Robot Initial
States. Raw rows are in
`outputs/libero_runtime/expert-optimization/top-drawer-mirror-regrasp.jsonl`.

A second top-drawer fallback handles interference during the carry.
It moves the held bowl out past the drawer, levels it from its
measured orientation, and aligns across the opening before moving
inward. The placement is referenced to the moving drawer and lowers
the bowl toward the tray floor. This path is tried only after the
previous paths fail in the planning simulator and must remain
successful after release.

All 45 Plus Robot Initial States for this task passed, one more than
the previous revision. Both previously failing states passed with
RGB rendering and retained success after release and 80 additional
diagnostic steps. All 10 original locked states passed. The paired
catalog is now 9,991/10,030 overall and 1,549/1,550 in Robot Initial
States. Raw rows are in
`outputs/libero_runtime/expert-optimization/top-drawer-clearance-path.jsonl`.

For the microwave mug task, initial arm motion can inadvertently
swing the open door into the transfer path. The additional preview
candidate retreats from the door before crossing to the mug. If the
handle motion leaves the door almost closed after insertion, it
finishes with a push against the panel and withdraws. The planning
rollout only selects the candidate if the cup stays in the oven and
the door remains shut after withdrawal.

The task passed all 42 Plus Robot Initial States, one more than the
previous revision. All 39 Objects Layout variants were rerun, with
38 successes and no regression. The saved candidate also passed RGB
verification, with the cup released and the door closed after 80
additional diagnostic actions. All ten locked original states
passed. The paired catalog contains 9,992/10,030 successes and all
1,550 Robot Initial States pass. Raw rows are in
`outputs/libero_runtime/expert-optimization/microwave-door-clearance.jsonl`.

The microwave preview now also covers changed fixture layouts. If the
nominal and door-clearance paths fail the release-and-settle check,
a deeper placement leaves more room for the door to swing shut.
The remaining layout passed with RGB enabled and remained closed with
the released mug inside after 80 additional diagnostic steps.

All 278 official Plus variants for this task passed in the state
benchmark, including all 39 object layouts and all 42 robot starts,
with no paired regression. The overall paired catalog is now
9,993/10,030. Raw rows are in
`outputs/libero_runtime/expert-optimization/microwave-deep-seat.jsonl`.

For a relocated bowl, the forearm can push the open drawer shut
during the grasp. An additional preview moves the bowl to a clear
spot with the drawer shut, pulls the handle with the mirrored wrist,
and then regrips the bowl for placement. The preview tests the
original placement first and requires settled release before
selecting the new path.

The 45 Plus object layouts for this task improved from 40 to 41
successes, with no regression. The recovered layout passed with RGB
enabled and the released bowl remained in the drawer after 80
diagnostic steps. All ten locked original states passed. The paired
catalog is now 9,994/10,030. Raw rows are in
`outputs/libero_runtime/expert-optimization/top-drawer-stage-before-opening.jsonl`.

The carton task now previews a tilted placement with the bowl left
in its original position when the relocation candidates fail. A
separate rollout confirms the carton has been released and remains
inside after settling.

The 43 Plus object layouts improved from 39 to 40 successes. All 47
robot starts and all ten original locked states passed. The recovered
layout also passed with RGB enabled after release and 80 diagnostic
steps. The paired catalog is now 9,995/10,030. Raw rows are in
`outputs/libero_runtime/expert-optimization/carton-without-bowl-relocation.jsonl`.

### Official layouts that eject objects during reset

Five remaining layouts have overlapping collision bodies in the
official initial state. During the standard 30 settling steps, a
required object or basket slides or falls out of reach before the
expert receives its first observation. The minimum distance from the Panda base to the
target's collision AABB was compared against a conservative 1.496 m
bound on any robot collision geom. The bound sums link translations,
joint-anchor excursions and the gripper's full prismatic travel.

| Suite | Official ID | Target | Initial overlap | Nearest distance after reset |
|---|---:|---|---|---:|
| libero_object | 1976 | Chocolate pudding | Alphabet soup carton | 4.083 m |
| libero_goal | 2168 | Receiving bowl | Plate | 2.485 m |
| libero_10 | 1954 | Moka pot | Frying pan | 2.105 m |
| libero_10 | 1959 | Moka pot | Frying pan | 2.181 m |
| libero_object | 2168 | Salad dressing basket | Alphabet soup carton | 1.787 m |

All five contribute to the official failure count. Reset contacts,
distance bounds and sampled poses are recorded in
`outputs/libero_runtime/expert-optimization/layout-reset-overlaps.jsonl`
and `outputs/libero_runtime/expert-optimization/layout-reset-positions.jsonl`.
The basket contact and reach trace is in
`outputs/libero_runtime/expert-optimization/basket-reset-obstructions.jsonl`.

### Fixed obstructions in the middle-drawer layouts

The official middle-drawer predicate requires a joint position below
−140 mm. Four layouts place the fixed wine rack inside the drawer's
slide path. Three runs first contact the rack before 23 mm of travel
and stop near that contact. The remaining layout starts with the
drawer pinched against its own cabinet base and the rack. A geometry
sweep on a separate MuJoCo state identified these fixed obstructions.

| Official ID | Most open joint reached in rollout | First joint position with fixed overlap | Deepest rack overlap on slide path |
|---|---:|---:|---:|
| 1921 | −6.8 mm | −6.8 mm | 24.8 mm |
| 1923 | −1.6 mm | −3.5 mm | 21.2 mm |
| 1926 | −19.9 mm | −21.9 mm | 7.4 mm |
| 1931 | +15.3 mm | +15.2 mm | 37.8 mm |

The rack and cabinet base have no joints. The geometry sweep leaves
the official initial state and runtime untouched. Raw results are in
`outputs/libero_runtime/expert-optimization/middle-drawer-fixed-obstructions.jsonl`
and `outputs/libero_runtime/expert-optimization/middle-drawer-contact-trace.jsonl`.

### Low carton beside a taller movable object

The cream-cheese basket preview can clear a taller nearby object
along the tabletop and then pinch the carton across its narrow
faces. The alternate path must release the carton and retain the
official success predicate after settling. This task's preview
accepts absolute reset-state round-off of at most 1e-11. The
measured RGB versus headless difference was below 1e-12.

The 27 Plus layouts improved from 26 to 27 successes. The recovered
case passed the ordinary RGB entry point and stayed in the basket
after release and 80 diagnostic steps. All 10 locked original states
passed. The paired catalog now contains 9,996/10,030 successes.
Raw rows are in
`outputs/libero_runtime/expert-optimization/low-carton-neighbor-clearance.jsonl`.

### Clearance before placing both cartons in the basket

The paired cream-cheese and butter task now previews clearing a
taller neighbor from the cheese carton before picking up the two
targets. The clearance step excludes both goal objects from its
obstacle candidates. The checked rollout releases both cartons and
verifies they stay in the basket after settling.

The 34 Plus object layouts passed, improving from 33/34. The original
task passed all ten locked states. The shared single-carton clearance
path also passed all 27 layout cases. The recovered pair passed RGB
verification and both cartons stayed in the basket after 80 additional
diagnostic steps. The paired catalog is now 9,997/10,030. Raw Plus rows
are in `outputs/libero_runtime/expert-optimization/paired-carton-neighbor-clearance.jsonl`.

### Two additional bowls ejected during reset

A reach check centred at the Panda's fixed first joint sums the
distances between successive arm joint anchors, full finger-joint
travel, and collision-geometry radii. Excluding the stationary
pedestal gives a conservative 1.145 m bound for moving collision
geometry in these scenes. The seven reset-ejection cases all
exceed this bound after the standard reset.

| Suite | Official ID | Initial overlap | Nearest distance to first joint after reset |
|---|---:|---|---:|
| libero_spatial | 1882 | Bowl and middle drawer | 1.512 m |
| libero_spatial | 1901 | Bowl and plate | 1.523 m |

Both bowls contact the floor after 30 no-op settling actions, before
expert control. They remain in the official denominator. The reach,
reset pose and contact traces are under
`outputs/libero_runtime/expert-optimization/moving-arm-reset-reach.jsonl`,
`outputs/libero_runtime/expert-optimization/floor-bowl-reset-positions.jsonl`
and `outputs/libero_runtime/expert-optimization/floor-bowl-reset-contacts.jsonl`.

### Sideways moka pot recovery

The dual-pot expert can preview a recovery when a pot rests on its side.
The planner samples the live collision geometry and ranks top-down
approaches by joint-limited IK, obstacle clearance, and simultaneous contact
with both gripper pads. The recovery lifts the pot, rolls it toward upright
above its support, and lowers it before releasing. This avoids carrying the
pot sideways past the first pot. Selection requires the official predicate
to remain true after release and 60 settling steps in the preview.

The recovered layout passed the RGB and physics-only entry points in
512 control steps. Both pots were upright, released, and still on the
stove after 80 additional diagnostic steps. All ten locked original
states passed. All 25 affected Plus layouts passed, improving from 24/25.
The paired catalog now contains 9,998/10,030 successes. Raw rows are in
`outputs/libero_runtime/expert-optimization/tipped-moka-pot.jsonl` and the
RGB and physics traces are in `tipped-moka-pot-rgb-trace.jsonl` and
`tipped-moka-pot-physics-trace.jsonl` in the same directory.

### Book placement diagnostics

The two remaining book layouts start with the book touching both a movable
ink carton and the desk caddy. A lateral push moved the carton by 63 to
67 mm in the two layouts, but the book still failed to reach the caddy.
Direct pinches aligned to the collision geometry and paired-pad pose
searches also failed to produce a complete rollout. The diagnostic traces
are under `outputs/libero_runtime/remaining/book-closed-loop`.

### Sliding tableware clear before placement

The plate-push expert previews a low rim pinch when direct pushing stalls.
It slides the plate diagonally at constant tool height to clear the fixture,
releases it, then finishes with short pushes. The recovered layout passed
both RGB and physics-only runs in 437 control steps and remained in the
goal after 80 additional diagnostic steps. The 46 affected Plus layouts
improved from 41 to 42 successes, with no regression. All ten locked
original states passed.

The bowl-placement expert previews a similar recovery for displaced bowls.
The pose search ranks the rim on the arm-facing side and tilts the wrist to
reach it. The expert unloads the table contact slightly, draws the bowl
diagonally into reach, releases it, and replans the grasp from the new
position. The preview verifies a released object remains in the goal after
settling.

Both RGB and physics-only runs recovered the stove placement in 286
control steps. The bowl stayed on the stove and clear of the jaws after
80 additional diagnostic steps. Each of the original bowl-on-stove and
bowl-on-plate tasks passed its ten locked states.

The 28 bowl-on-stove layouts improved from 26 to 27 successes, and the
44 bowl-on-plate layouts stayed at 40 successes. There were no regressions
among the 72 layouts. The previous sideways moka-pot recovery also passed
with the updated pose search. The paired Plus catalog now has
10,000/10,030 successes. Raw results are in
`outputs/libero_runtime/expert-optimization/plate-rim-slide.jsonl`
and `outputs/libero_runtime/expert-optimization/bowl-rim-slide.jsonl`.

### Oblique rim clearance for shallow plates

When the existing plate paths fail, the expert previews an oblique rim
pinch. It tilts the wrist so the pads meet the thin rim, then slides the
plate on its support and finishes with short pushes. A second path
uses a wider angle and longer slide to clear the obstruction.
Both paths must release the plate and retain the official predicate
after settling before the expert selects them.

The 46 affected Plus layouts improved from 42 to 44 successes with no
regression. The recovered layouts completed in 566 and 441 control steps
in both RGB and physics-only mode. Both plates remained in the target
after 80 diagnostic steps. The original task passed all ten locked states.
The paired Plus catalog now contains 10,002/10,030 successes. Raw results
are in `outputs/libero_runtime/expert-optimization/oblique-plate-rim-clearance.jsonl`.

### Regrasp after sliding a plate clear

A two-stage preview can clear the cabinet with a steep oblique pinch,
release the plate, and recompute its second grasp from the new pose.
The second slide follows the destination direction. The previously
failing layout passed in 289 control steps in RGB and physics-only
modes. The plate remained in the goal after release and 80 diagnostic
steps.

The 46 affected Plus layouts improved from 44 to 45 successes, with no
regression. All ten original locked states passed. The paired catalog
now contains 10,003/10,030 successes. Raw results are in
`outputs/libero_runtime/expert-optimization/plate-rim-regrasp.jsonl`.

For the remaining far-bowl layouts, a separate joint-space probe sampled
poses using both pad-to-object distances and fixture collisions. In one
upper-drawer layout the static probe found sub-millimetre distances at
both pads. Replaying the nearby poses through the standard controller
still failed to establish a stable grasp. The traces are in
`outputs/libero_runtime/remaining/oblique-recovery`.

### Shortening the final plate stroke as the goal approaches

After the oblique clearance slides, the expert can push with closed jaws
close to the table. It recomputes the approach from the measured plate
center after each stroke and shortens the subsequent stroke to the
remaining distance. The last failing Plus plate layout completed in 495
steps in RGB and physics-only modes. The released plate was still inside
the goal after 80 additional diagnostic steps.

The paired push-plate matrix now passes all 46 Plus layouts. The matrix
combines the full run before the last fallback with final-code reruns of the
four previously difficult layouts. The paired catalog contains
10,004/10,030 successes. Raw results are in
`outputs/libero_runtime/expert-optimization/plate-final-corrective-stroke.jsonl`.

### Remaining layout failures

A physics-only rerun at `e377089` loaded all 26 remaining official Plus
layouts and reproduced all 26 failures. The paired catalog passes
10,004/10,030 cases (99.74%). Objects Layout passes 1,499/1,525 (98.30%).
The other six perturbation categories pass every official case: Robot
Initial States 1,550/1,550, Camera Viewpoints 1,599/1,599, Sensor Noise
1,601/1,601, Language Instructions 1,537/1,537, Light Conditions
1,142/1,142, and Background Textures 1,076/1,076. The upper-drawer bowl
task passes 41/45 object layouts and 320/324 cases across all seven
categories.

| Cases | Finding |
|---:|---|
| 7 | During the official reset, a required object moved out of reach before the expert sent its first command. Its nearest collision bounds were 1.512–4.094 m from the shoulder, against a conservative 1.145 m bound for the moving arm geometry. |
| 4 | A fixed wine rack blocked the middle drawer. Contact appeared within the first 22 mm of travel, and the farthest measured opening was 19.9 mm. The official goal requires 140 mm. |
| 15 | Four bowls for the upper drawer, four bowls for the plate, one bowl for the stove, two bowls for the cabinet top, two cheese placements, and two books remained unresolved. |

For distant bowls, closing the jaws at poses picked by a joint-space
contact search did not establish a stable grasp through the standard
7D controller. Pulling a bowl with a grasped bottle moved it about 31 mm
horizontally in the best tested case, with no task completions. For the
books, a shadow-state search found poses with both pads in contact.
Commands through the standard controller using those poses, object-relative
tracking, aperture adjustment, and collision-screened approaches yielded
no completions. These experiments leave the 15 outcomes unresolved.

The 26 cases remain in the official denominator. The exact rerun and the
reset and drawer contact traces are under `outputs/libero_runtime/expert-optimization/`
on 4090rog in `final-residual-layouts-e377089.jsonl`,
`moving-arm-reset-reach.jsonl`, `middle-drawer-fixed-obstructions.jsonl`,
and `middle-drawer-contact-trace.jsonl`.

At the same code revision, the original LIBERO regression passed all
400 locked states, ten per task across all 40 tasks. The episode results
are in `outputs/libero_runtime/expert-optimization/final-original-e377089.jsonl`.

## Shared planning regression check against 19ad470

Plate pushing, paired carton placement and microwave entry now select planning
alternatives using task goals and scene state across both benchmarks. Random
resets can use the preview environment after state matching. Other skills
still include perturbation-specific conditions.

| Original task | Official (50), before → after | Random (50), before → after |
| --- | --- | --- |
| Plate to stove front | 44 → 48 | 35 → 47 |
| Cream cheese and butter to basket | 49 → 50 | 38 → 50 |
| Mug into microwave and close | 41 → 47 | 43 → 48 |

Initial state hashes matched for all official cases and both non-microwave
random sets. Microwave official cases 30, 34 and 36 regressed while nine
recovered. Only one microwave random reset matched, so compare independent
rates for that column. The 300 trials cover the planning changes during
development. The final wrist gate was spot checked separately.
Plus smoke checks passed 21/21 (one per task and perturbation type) and
3/3 with RGB for robot starts. These checks do not measure perception
robustness or update the full benchmark scores. Local run artifacts on
4090rog are under outputs/libero_runtime/generalization.ambnTH/.

## Seeded demonstrations with varied motion

Run from the repository root in the LIBERO environment. The positional
number selects the official start by default. With --sample-layout it
seeds the standard layout sampler. Use independent layout and motion seeds
across episodes and reserve evaluation starts.

```sh
python examples/libero/record_expert.py libero_spatial 2 7000 outputs/demo7000 --sample-layout --motion-seed 7000
python examples/libero/replay_expert.py outputs/demo7000
```

The optional motion seed varies the collision-checked starting arm pose,
approach waypoint, speed and transfer path. The controller corrects the
offset before descent. Use the success label to select demonstrations.
New recordings encode xyzw EEF quaternions with robosuite quat2axisangle
and retain image/image2 and the signed OSC gripper command. At inference
use the same rotation conversion, including for checkpoints trained with
image2. Older SciPy recordings require their original processor.

Small 4090rog check with sampled layouts and motion seeds 7000 through
7007 per task. Values are the norm of the three position standard
deviations in mm at frame index 30 over successful demonstrations.
Official values use the corresponding local no_noops task.

| Suite and task index | Success | Official | Varied |
|---|---:|---:|---:|
| spatial 2 | 8/8 | 48.2 | 34.6 |
| spatial 7 | 7/8 | 34.7 | 39.4 |
| object 1 | 8/8 | 48.2 | 56.9 |
| goal 0 | 8/8 | 33.3 | 56.4 |
| 10 1 | 8/8 | 45.0 | 123.0 |

The stove bowl timed out in placement once. Fixed-frame spread includes
effects of speed and object order. Downstream policy generalization requires
a separate training and rollout comparison.

## Coverage-aware motion planning for demonstrations

Use the LIBERO interpreter with the repository src on PYTHONPATH. The planner
previews sampled layouts without cameras and saves a JSON plan. The positional
seed in the recorder selects the layout with --sample-layout. Use each selected
entry's seed, motion_seed and profile together. For example, the following
commands preview eight starts and record one selected demonstration.

```sh
python examples/libero/plan_demonstrations.py libero_object 3 outputs/bbq.json --start 412300 --profiles arc curve
python examples/libero/record_expert.py libero_object 3 412306 outputs/bbq_demo --sample-layout --motion-seed 535763 --motion-profile curve
python examples/libero/replay_expert.py outputs/bbq_demo
```

The planner checks reset consistency across profiles. For each seed it chooses
one successful route, maximizing the weakest coverage ratio across the group.
It stops with a nonzero status if any start has no solution or a threshold is
missed. The plan retains attempt outcomes. Validate recorded data separately
because contact outcomes may vary between RGB and state-only simulation.

The reference file contains aggregate statistics from 1,693 local LIBERO
no_noops demonstrations. Each vector contains TCP position spread at indices
0, 10 and 30 in mm, mean path spread in mm, mean pairwise geodesic wrist
angle in degrees, mean spread of translational command magnitudes and episode
length spread in frames. Path metrics use 41 equally spaced fractions of
completion. Spread uses population standard deviation, combined by Euclidean
norm for xyz.

In the 4090rog development sweep, the arc baseline completed 314/320 starts
with 23/40 tasks meeting all targets. After route previews, rerunning fixed
choices with the merged expert completed 315/320 with 40/40 tasks meeting
the seven targets over successful rollouts. Long tasks reached 79/80.
These are in-sample results with eight starts per task, excluding preview
costs. Five tasks still had a failure and require additional planning for
a full eight-demo batch. One 220-step camera recording replayed exactly.
