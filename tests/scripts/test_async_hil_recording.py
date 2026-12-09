from threading import Event
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from lerobot.policies.action_chunk_buffer import AsyncActionBuffer, AsyncInferenceConfig
from lerobot.policies.evo1.async_inference import AsyncEvo1Inference
from lerobot.scripts.recording_loop import record_loop
from lerobot.teleoperators import Teleoperator


@pytest.mark.parametrize("remote_backend", [False, True])
def test_hil_discards_inflight_chunk_and_records_sent_actions(remote_backend):
    events = {"exit_early": False, "toggle_intervention": False}
    policy = SimpleNamespace(
        config=SimpleNamespace(n_action_steps=40, binarize_gripper=False),
        _rtc_enabled=lambda: False,
    )
    engine = AsyncEvo1Inference(
        policy, None, None, AsyncInferenceConfig(20, 4), task="", robot_type="", action_dim=1
    )
    engine.uses_raw_observation = remote_backend
    release_prediction = Event()
    prediction_inputs = []
    trace, frames, requested = [], [], []
    observations = 0

    def predict(obs, reset):
        position = obs["joint.pos"] if remote_backend else obs["observation.state"].item()
        prediction_inputs.append((position, reset))
        first = len(prediction_inputs) == 1
        if first:
            assert release_prediction.wait(2)
        actions = np.full((40, 1), 99 if first else 5, dtype=np.float32)
        return actions, perf_counter()

    def observe():
        nonlocal observations
        observations += 1
        if observations in (4, 9):
            events["toggle_intervention"] = True
        if observations == 10:
            release_prediction.set()
        if observations == 19:
            events["exit_early"] = True
        return {"joint.pos": float(observations)}

    def send(action):
        requested.append(action["joint.pos"])
        return {"joint.pos": action["joint.pos"] - 1}

    def add_frame(frame):
        frames.append(frame)
        dataset.episode_buffer["size"] += 1

    features = {
        name: {"dtype": "float32", "shape": (1,), "names": ["joint.pos"]}
        for name in ("action", "observation.state", "complementary_info.policy_action")
    }
    for key in ("is_intervention", "state", "collector_policy_id"):
        features[f"complementary_info.{key}"] = {}
    dataset = SimpleNamespace(fps=100, features=features, add_frame=add_frame, episode_buffer={"size": 0})
    robot = SimpleNamespace(get_observation=observe, send_action=send, robot_type="bi_so_follower")
    teleop = MagicMock(spec=Teleoperator)
    def read_leader():
        if teleop.get_action.call_count == 1:
            raise ConnectionError("bad packet")
        return {"joint.pos": 12.0}

    teleop.get_action.side_effect = read_leader
    engine._predict = predict

    try:
        record_loop(
            robot, events, 100, lambda pair: pair[0], lambda pair: pair[0], lambda observation: observation,
            dataset=dataset, policy=None if remote_backend else policy, teleop=teleop, control_time_s=2, single_task="test",
            async_engine=engine, async_trace=trace, policy_sync_executor=SimpleNamespace(teleop=teleop),
        )
    finally:
        release_prediction.set()
        engine.close()

    assert prediction_inputs[0][0] < 4
    assert prediction_inputs[1][0] >= 10 and all(reset for _, reset in prediction_inputs)
    assert set(requested) == {5.0, 12.0}
    assert any(row["transition"] == "takeover" for row in trace)
    failed = [row for row in trace if row["status"] == "teleop_read_error"]
    assert len(failed) == 1 and "frame_index" not in failed[0] and "sent_target" not in failed[0]
    assert any(row["transition"] == "release" and row["status"] == "waiting_for_policy" for row in trace)
    assert any(event.get("invalidated") for row in trace for event in row.get("chunk_events", []))

    recorded = [row for row in trace if "frame_index" in row]
    assert [row["frame_index"] for row in recorded] == list(range(len(frames)))
    for frame, row in zip(frames, recorded, strict=True):
        assert frame["action"].item() == row["sent_target"]["joint.pos"]
        assert bool(frame["complementary_info.is_intervention"].item()) == (row["status"] == "human")
    assert teleop.send_feedback.called
    assert all(call.args[0] == {"joint.pos": 4.0} for call in teleop.send_feedback.call_args_list)


def test_new_episode_requests_chunk_at_tick_zero():
    engine = AsyncActionBuffer(AsyncInferenceConfig(refill_steps=4, blend_steps=2), horizon=8, action_dim=1)
    engine._predict = lambda observation, reset: (np.zeros((8, 1)), perf_counter())
    try:
        engine.chunk_start = 5000
        engine.chunk = np.zeros((8, 1))
        engine.invalidate()
        assert engine.step({}, 0) is None
        assert engine.pending is not None
        engine.pending.result(timeout=1)
    finally:
        engine.close()
