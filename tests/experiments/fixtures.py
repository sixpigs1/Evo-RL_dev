from pathlib import Path

from lerobot.experiments.algorithms import LinearBC

from .test_loops import CountingAlgorithm, TinyEnvironment


class InterruptibleBC(LinearBC):
    def __init__(self, context):
        super().__init__(context)
        self.calls = 0

    def update(self, batch):
        metrics = super().update(batch)
        self.calls += 1
        marker = Path(self.context.parameters["failure_marker"])
        if self.calls == 3 and not marker.exists():
            marker.touch()
            raise KeyboardInterrupt("simulated power/interruption between checkpoints")
        return metrics

    def state_dict(self):
        return {**super().state_dict(), "calls": self.calls}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.calls = state["calls"]


class InterruptibleOnline(CountingAlgorithm):
    def act(self, observation, *, deterministic):
        marker = Path(self.context.parameters["failure_marker"])
        if len(self.history) >= 2 and not marker.exists():
            marker.touch()
            raise KeyboardInterrupt("simulated rollout interruption")
        return super().act(observation, deterministic=deterministic)


def make_environment(parameters):
    return TinyEnvironment()
