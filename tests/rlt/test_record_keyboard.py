import os
import pty
import termios
import time

import pytest

from lerobot.utils import control_utils


def test_record_controls_from_ssh_terminal(monkeypatch):
    master, slave = pty.openpty()

    try:
        with os.fdopen(slave) as terminal:
            original_attrs = termios.tcgetattr(terminal)
            monkeypatch.setattr(control_utils.sys, "stdin", terminal)
            monkeypatch.setattr(control_utils, "is_headless", lambda: True)
            monkeypatch.setattr(control_utils, "INTERVENTION_TOGGLE_COOLDOWN_S", 0)
            listener, events = control_utils.init_keyboard_listener(
                intervention_toggle_key=" ",
                rl_phase_key="r",
                episode_success_key="s",
                episode_failure_key="f",
                end_success_key="s",
                end_failure_key="f",
            )

            def press(key, event, expected=True):
                os.write(master, key)
                deadline = time.monotonic() + 1
                while events[event] != expected and time.monotonic() < deadline:
                    time.sleep(0.005)
                assert events[event] == expected

            try:
                press(b"R", "start_rl_phase")
                events["start_rl_phase"] = False
                press(b"r", "start_rl_phase")
                press(b" ", "toggle_intervention")
                events["toggle_intervention"] = False
                press(b" ", "toggle_intervention")
                press(b"S", "episode_outcome", "success")
                assert events["exit_early"] and not events["end_phase_success"]
                press(b"f", "episode_outcome", "failure")
                assert not events["end_phase_failure"]
                press(b"\x1b[D", "rerecord_episode")
                events["exit_early"] = False
                press(b"\x1b[C", "exit_early")
                press(b"\x1b", "stop_recording")
            finally:
                listener.stop()
            assert termios.tcgetattr(terminal) == original_attrs
    finally:
        os.close(master)


@pytest.mark.parametrize(("key", "phase_event"), [("s", "end_phase_success"), ("f", "end_phase_failure")])
def test_phase_outcome_keys_without_episode_bindings(monkeypatch, key, phase_event):
    class Listener:
        def __init__(self, callback):
            self.callback = callback

        def start(self):
            pass

    monkeypatch.setattr(control_utils, "is_headless", lambda: True)
    monkeypatch.setattr(control_utils.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(control_utils, "TTYKeyboardListener", Listener)
    listener, events = control_utils.init_keyboard_listener(end_success_key="s", end_failure_key="f")
    listener.callback(key)
    assert events[phase_event]
    assert events["episode_outcome"] is None
    assert not events["exit_early"]
