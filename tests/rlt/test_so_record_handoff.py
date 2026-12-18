from types import SimpleNamespace

import pytest
import torch

from evo_rlt.adapters.lerobot.record import hil, loop


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize(
    ("termination", "expected_outcome"),
    [("timeout", loop.EPISODE_FAILURE), ("exit_early", None), ("success", loop.EPISODE_SUCCESS)],
)
def test_so_feedback_and_intervention_use_measured_joint_positions(
    monkeypatch, tmp_path, parallel, termination, expected_outcome
):
    events = {"exit_early": False}
    signals = (
        "start_rl_phase", "toggle_intervention", None, "toggle_intervention", "start_rl_phase", None
    )
    joint = "left_shoulder_pan.pos"

    class Robot:
        robot_type = "test"
        action_features = {joint: float}

        def __init__(self):
            self.sent = []

        def get_observation(self):
            return {joint: float(10 + len(self.sent))}

        def send_action(self, action):
            index = len(self.sent)
            self.sent.append(action[joint])
            if signals[index] is not None:
                events[signals[index]] = True
            if index == len(signals) - 1:
                if termination == "exit_early":
                    events["exit_early"] = True
                elif termination == "success":
                    events["episode_outcome"] = loop.EPISODE_SUCCESS
            return action

    class Leader:
        def __init__(self):
            self.feedback = []
            self.manual = True

        def set_manual_control(self, enabled):
            self.manual = enabled

        def get_action(self):
            return {joint: -40.0 if len(robot.sent) < 3 else -37.0}

        def send_feedback(self, pose):
            self.manual = False
            self.feedback.append(pose[joint])

    class Policy:
        config = SimpleNamespace(device="cpu", use_amp=False, input_features={})

        def reset(self):
            self.phase = 0.0

        def set_rl_mode(self):
            self.phase = 1.0

        def set_vla_mode(self):
            self.phase = 0.0

        def interrupt_chunk(self):
            pass

        def pop_step_metadata(self):
            return SimpleNamespace(phase=self.phase, source_type=self.phase)

    class Dataset:
        fps = 30
        root = tmp_path
        features = {
            key: {"dtype": "float32", "shape": (1,), "names": [joint]}
            for key in ("action", "observation.state", "complementary_info.policy_action")
        }

        def __init__(self):
            self.frames = []
            self.episode_buffer = {"size": 0}

        def add_frame(self, frame):
            self.frames.append(frame)
            self.episode_buffer["size"] += 1

    robot, leader, policy, dataset = Robot(), Leader(), Policy(), Dataset()
    replay = []
    monkeypatch.setattr(loop, "Teleoperator", Leader)
    monkeypatch.setattr(loop, "time", SimpleNamespace(perf_counter=lambda: len(robot.sent)))
    monkeypatch.setattr(loop, "precise_sleep", lambda duration: None)
    monkeypatch.setattr(
        loop, "_predict_policy_action_with_acp_inference", lambda **kw: torch.tensor([[20 + policy.phase]])
    )
    processor = SimpleNamespace(reset=lambda: None)
    executor = hil.PolicySyncDualArmExecutor(robot, leader, parallel, follow_follower_pose=True)
    try:
        loop.record_loop(
            robot=robot,
            events=events,
            fps=30,
            teleop_action_processor=lambda value: value[0],
            robot_action_processor=lambda value: value[0],
            robot_observation_processor=lambda value: value,
            teleop=leader,
            policy=policy,
            preprocessor=processor,
            postprocessor=processor,
            dataset=dataset,
            single_task="test handoff",
            control_time_s=7 if termination == "exit_early" else 6,
            timeout_is_failure=True,
            policy_sync_executor=executor,
            rlt_online_collector=SimpleNamespace(on_frame=lambda **kwargs: replay.append(kwargs)),
            rl_phase_key_toggles_critical_phase=True,
            rl_phase_double_tap_window_s=0.0,
            play_sounds=False,
        )
    finally:
        executor.shutdown()
    assert events.get("episode_outcome") == expected_outcome
    assert robot.sent == [20, 21, 12, 15, 21, 20]
    assert leader.feedback == [10, 11, 14, 15]
    assert [frame["source_type"] for frame in replay] == [0, 1, 2, 2, 1, 0]
    assert [frame["action"].item() for frame in replay] == robot.sent
