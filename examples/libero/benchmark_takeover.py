"""Compare a nominal continuation and expert recovery after matching physical faults."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import numpy as np

from lerobot.envs.libero import LiberoEnv, _get_suite
from lerobot.envs.libero_expert import LiberoExpert, SUPPORTED_SUITES

RATE = np.array([.19, .19, .19, .12, .12, .12])


class RecoveryMonitor:
    """Monitor end-effector progress and unplanned losses of the intended object."""

    def __init__(self, expert, target, bounds=None):
        self.expert = expert
        self.target = target
        self.bounds = bounds
        self.last_tcp = expert.tcp
        self.last_position = expert.position(target) if target else None
        self.had_object = False
        self.no_progress = self.settled = 0

    def tick(self, proposed):
        tcp = self.expert.tcp
        moving = np.linalg.norm(proposed[:3]) > .20
        self.no_progress = self.no_progress + 1 if moving and np.linalg.norm(tcp-self.last_tcp) < .001 else 0
        self.last_tcp = tcp
        if self.target:
            position = self.expert.position(self.target)
            held = self.expert._held(self.target)
            stopped = np.linalg.norm(position-self.last_position) < .001
            self.last_position = position
            if held:
                self.had_object = True
            if proposed[6] < 0:
                self.had_object = False
            self.settled = self.settled + 1 if self.had_object and not held and stopped else 0
            if self.settled >= 8:
                if self.bounds is not None:
                    lo, hi = self.bounds
                    if np.linalg.norm(np.maximum(np.maximum(lo-position[:2], position[:2]-hi), 0)) >= .02:
                        return "displaced_object"
                return "lost_grasp"
        # During a handle pull, sustained load can precede visible movement.
        stall_steps = 40 if self.target is None else 16
        if self.no_progress >= stall_steps:
            return "stalled"



def reset(env, seed):
    env.reset(seed=seed, options={"init_state_index": seed})


def step(env, trace, action):
    action = np.asarray(action, dtype=np.float32)
    trace.append(action.copy())
    _, _, terminated, truncated, info = env.step(action)
    return terminated or truncated, bool(info["is_success"])


def target_for(expert):
    return next((g[1] for g in expert.env.parsed_problem["goal_state"]
                 if len(g) == 3 and g[1] in expert.env.objects_dict), None)


def nominal(env, seed):
    reset(env, seed)
    expert = LiberoExpert(env)
    actions, pickup, target = [], None, target_for(expert)
    monitor = RecoveryMonitor(expert, target)
    false_trigger = None
    while not expert.failure:
        action = expert.action()
        if pickup is None and target and expert.stage == "transfer" and expert._held(target):
            pickup = len(actions)
        done, success = step(env, actions, action)
        if done:
            break
        false_trigger = false_trigger or monitor.tick(action)
    return actions, pickup, target, success, false_trigger


def fault_prefix(env, seed, kind, nominal_actions, pickup, name, bounds, automatic):
    reset(env, seed)
    expert = LiberoExpert(env)
    support_height = expert.position(name)[2] if name else None
    start = min(25, len(nominal_actions) // 2) if kind == "stall" else pickup
    if not start:
        return None, None, {"reason": "no_grasped_transfer"}
    actions = []
    monitor = RecoveryMonitor(expert, name, bounds)
    for action in nominal_actions[:start]:
        step(env, actions, action)
        monitor.tick(action)
    proposal = nominal_actions[start].copy()
    if kind != "stall":
        proposal[6] = 1.
    if kind == "stall" and np.linalg.norm(proposal[:3]) <= .20:
        proposal[0] = .35
    if kind != "stall":
        original = expert.position(name)
    if kind == "offset":
        lo, hi = bounds
        delta = min((lo[0] - .05 - original[0], hi[0] + .05 - original[0]), key=abs)
        delta = np.copysign(max(abs(delta), .065), delta)
        expert.previous[:] = actions[-1][:3]
        expert.angular[:] = actions[-1][3:6]
        expert.grip = 1.
        for action in expert._move("carry_to_offset", expert.tcp + [delta, 0., 0.], 35):
            if step(env, actions, action)[0]:
                return None, None, {"reason": "terminated_during_offset"}
    stable = 0
    trigger = None
    last = expert.tcp if kind == "stall" else expert.position(name)
    for tick in range(64):
        action = actions[-1].copy()
        action[:6] -= np.clip(action[:6], -RATE, RATE)
        if kind != "stall" and tick >= 6:
            action[6] = -1
        if step(env, actions, action)[0]:
            return None, None, {"reason": "terminated_during_fault"}
        current = expert.tcp if kind == "stall" else expert.position(name)
        eligible = kind == "stall" or (tick >= 9 and not expert._held(name))
        stable = stable + 1 if eligible and np.linalg.norm(current-last) < .001 else 0
        last = current
        if automatic:
            signal = monitor.tick(proposal)
            if signal is not None:
                trigger = signal
            ready = trigger is not None and stable >= (1 if trigger == "stalled" else 8)
            if kind != "stall" and trigger == "stalled":
                ready = False
        else:
            ready = stable >= 20
        if ready:
            break
    else:
        return None, None, {"reason": "fault_did_not_settle_or_detect"}
    diagnostics = {"trigger": trigger if automatic else "scheduled_handoff"}
    if kind != "stall":
        diagnostics["displacement_m"] = float(np.linalg.norm(last[:2]-original[:2]))
        if not (-.32 <= last[0] <= .34 and abs(last[1]) <= .38 and abs(last[2] - support_height) <= .10):
            return None, None, {**diagnostics, "reason": "outside_recoverable_table_region"}
        if bounds is not None:
            lo, hi = bounds
            diagnostics["outside_initial_range_m"] = float(np.linalg.norm(np.maximum(
                np.maximum(lo-last[:2], last[:2]-hi), 0)))
        if kind == "offset" and (diagnostics["displacement_m"] < .05 or diagnostics["outside_initial_range_m"] < .02):
            return None, None, {**diagnostics, "reason": "offset_below_threshold"}
    return actions, start, diagnostics


def compare(env, seed, kind, clean, bounds, automatic):
    nominal_actions, pickup, target, clean_success, false_trigger = clean
    prefix, start, diagnostics = fault_prefix(env, seed, kind, nominal_actions, pickup, target, bounds, automatic)
    result = dict(seed=seed, fault=kind, clean_success=clean_success, fault_generated=prefix is not None,
                  clean_trigger=false_trigger, **diagnostics)
    traces = {}
    if prefix is None:
        return result, traces
    result["trigger_frame"] = len(prefix)
    state = env._env.get_sim_state().copy()
    traces["fork_state"] = state
    for arm in ("control", "expert"):
        reset(env, seed)
        actions = []
        for action in prefix:
            step(env, actions, action)
        difference = float(np.max(np.abs(state - env._env.get_sim_state())))
        if difference > 1e-8:
            result.update(fault_generated=False, reason="prefix_state_mismatch", state_error=difference)
            return result, {}
        expert = LiberoExpert(env, previous_action=prefix[-1]) if arm == "expert" else None
        stages = ["prefix"] * len(prefix)
        for index in range(len(prefix), env._max_episode_steps):
            suffix = start + index - len(prefix)
            if expert:
                action = expert.action()
            elif suffix < len(nominal_actions):
                action = nominal_actions[suffix]
            else:
                action = np.r_[np.zeros(6), -1.]
            if expert and index == len(prefix):
                np.testing.assert_array_less(np.abs(action[:6] - prefix[-1][:6]), RATE + 1e-6)
            done, success = step(env, actions, action)
            stages.append(expert.stage if expert else "nominal_suffix")
            if done:
                break
        result.update({f"{arm}_success": success, f"{arm}_steps": len(actions)-len(prefix),
                       f"{arm}_stage": stages[-1], f"{arm}_prefix_error": difference})
        traces[arm] = np.stack(actions)
        traces[f"{arm}_stages"] = np.asarray(stages)
    return result, traces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=SUPPORTED_SUITES)
    parser.add_argument("task_id", type=int)
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--trace-dir", type=Path, default=Path("outputs/libero_takeover_traces"))
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        env = LiberoEnv(_get_suite(args.suite), args.task_id, args.suite, autoreset=False, camera_obs=False)
    try:
        frozen = np.random.default_rng(40809 + args.task_id).permutation(len(env._init_states))[:10]
        seeds = sorted(set(range(len(env._init_states))) - set(frozen))[:3] if args.development else frozen
        reset(env, int(seeds[0]))
        target = target_for(LiberoExpert(env))
        faults = ("stall", "drop", "offset") if target else ("stall",)
        bounds = None
        if target:
            positions = []
            for index in range(len(env._init_states)):
                reset(env, index)
                positions.append(LiberoExpert(env).position(target)[:2])
            bounds = np.min(positions, axis=0), np.max(positions, axis=0)
        for seed in map(int, seeds):
            clean = nominal(env, seed)
            for kind in faults:
                result, traces = compare(env, seed, kind, clean, bounds, args.auto)
                row = dict(suite=args.suite, task_id=args.task_id, auto=args.auto, **result)
                if traces and args.trace_dir:
                    args.trace_dir.mkdir(parents=True, exist_ok=True)
                    name = f"{args.suite}-{args.task_id}-{seed}-{kind}-{int(args.auto)}"
                    np.savez_compressed(args.trace_dir / f"{name}.npz", metadata=json.dumps(row), **traces)
                print(json.dumps(row), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
