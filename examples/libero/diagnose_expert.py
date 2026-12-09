"""Trace expert waypoints and official subgoals on development seeds."""

import argparse
from contextlib import redirect_stdout
import json
import sys

import numpy as np

from lerobot.envs.libero import LiberoEnv, _get_suite
from lerobot.envs.libero_expert import LiberoExpert, SUPPORTED_SUITES


class TracedExpert(LiberoExpert):
    def __init__(self, env, **kwargs):
        self.wrapper = env
        self.trace = []
        super().__init__(env, **kwargs)

    def _move(self, stage, goal, steps=35, tolerance=.009):
        yield from self._trace_stage(super()._move(stage, goal, steps, tolerance), stage, goal, tolerance)

    def _rim_move(self, stage, goal, steps, tolerance):
        yield from self._trace_stage(super()._rim_move(stage, goal, steps, tolerance), stage, goal, tolerance)

    def _hold(self, stage, grip, steps):
        yield from self._trace_stage(super()._hold(stage, grip, steps), stage, self.tcp, None)

    def _trace_stage(self, actions, stage, goal, tolerance):
        first = self.wrapper._elapsed
        start = self.tcp
        row = dict(stage=stage, start=first, tcp_start=start.tolist(), target=goal.tolist(),
                   error_start_m=float(np.linalg.norm(start-goal)))
        self.trace.append(row)
        for action in actions:
            yield action
            row.update(end=self.wrapper._elapsed, error_m=float(np.linalg.norm(self.tcp-goal)),
                       tcp_end=self.tcp.tolist())
        if tolerance is not None:
            row["within_tolerance"] = bool(np.linalg.norm(self.tcp-goal) < tolerance)


def run(env, seed):
    env.reset(seed=seed, options={"init_state_index": seed})
    expert = TracedExpert(env)
    goals = [tuple(g) for g in expert.env.parsed_problem["goal_state"]]
    satisfied = set()
    events = []
    previous_held = set()
    objects = {g[1] for g in goals if len(g) == 3 and g[1] in expert.env.objects_dict}
    while not expert.failure:
        _, _, terminal, truncated, info = env.step(expert.action())
        current = {i for i, goal in enumerate(goals) if expert.env._eval_predicate(goal)}
        held = {name for name in objects if expert._held(name)}
        if current != satisfied or held != previous_held:
            events.append(dict(step=env._elapsed, stage=expert.stage,
                               goal_gained=sorted(current-satisfied), goal_lost=sorted(satisfied-current),
                               acquired=sorted(held-previous_held), lost=sorted(previous_held-held),
                               object_positions={name: expert.position(name).tolist() for name in sorted(objects)}))
        satisfied, previous_held = current, held
        if terminal or truncated:
            break
    return dict(seed=seed, success=bool(info["is_success"]), stage=expert.stage, steps=env._elapsed,
                goals=goals, stages=expert.trace, transitions=events)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=SUPPORTED_SUITES)
    parser.add_argument("task", type=int)
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    with redirect_stdout(sys.stderr):
        env = LiberoEnv(_get_suite(args.suite), args.task, args.suite, autoreset=False, camera_obs=False)
    try:
        states = len(env._init_states)
        locked = set(np.random.default_rng(40809 + args.task).permutation(states)[:10])
        development = sorted(set(range(states))-locked)
        for seed in development[:args.count]:
            print(json.dumps(run(env, seed)), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
