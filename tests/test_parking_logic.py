"""parking_logic FSM: SEARCH -> FORWARD_AFTER_DETECT -> ... transitions."""
from __future__ import annotations

import numpy as np

from ctrl_zero.parking_logic import ParkingLogicConfig, ParkingLogicMission, ParkingLogicState


def _scan(right_mm: float) -> np.ndarray:
    # raw angle with raw_angle_for_ros_zero_deg=180: ROS = 180 - raw -> ROS 272 = raw -92 = 268
    return np.array([[268.0, right_mm], [0.0, 5000.0]], dtype=np.float32)


def _cfg(**kw) -> ParkingLogicConfig:
    base = dict(raw_angle_for_ros_zero_deg=180.0, search_speed=150, forward_after_detect_speed=90,
                forward_after_detect_s=1.0, stop_pause_s=0.5, arc_back_s=1.0,
                straight_back_from_lidar=False, straight_back_s=0.5, park_hold_s=0.5,
                exit_right_s=0.5, exit_straight_s=0.5)
    base.update(kw)
    return ParkingLogicConfig(**base)


def test_drive_only_never_parks_and_stops_after_limit() -> None:
    m = ParkingLogicMission(_cfg(search_only=True, search_only_max_s=2.0))
    t = 0.0
    while t < 1.9:
        cmd = m.step(_scan(1200.0), t)                  # a car right beside us: ignored
        assert m.state == ParkingLogicState.SEARCH and cmd.speed == 150
        t += 0.1
    cmd = m.step(_scan(1200.0), 2.05)
    assert m.state == ParkingLogicState.SEARCH and cmd.speed == 0
    assert cmd.reason == "parking_logic_drive_only_end"


def test_detect_then_forward_at_its_own_speed_then_reverse(capsys) -> None:
    m = ParkingLogicMission(_cfg())
    t = 0.0
    cmd = m.step(_scan(4000.0), t)
    assert m.state == ParkingLogicState.SEARCH and cmd.speed == 150
    t += 0.1
    cmd = m.step(_scan(1200.0), t)                      # first car seen
    assert m.state == ParkingLogicState.FORWARD_AFTER_DETECT and cmd.speed == 90
    seen = [m.state]
    while m.state != ParkingLogicState.EXIT_DONE and t < 20:
        t += 0.05
        cmd = m.step(_scan(1200.0), t)
        if m.state != seen[-1]:
            seen.append(m.state)
        if m.state == ParkingLogicState.FORWARD_AFTER_DETECT:
            assert cmd.speed == 90
        if m.state == ParkingLogicState.ARC_BACK:
            assert cmd.speed < 0 and cmd.steer == 100
    assert seen == [
        ParkingLogicState.FORWARD_AFTER_DETECT, ParkingLogicState.STOP_PAUSE,
        ParkingLogicState.ARC_BACK, ParkingLogicState.STRAIGHT_BACK,
        ParkingLogicState.PARK_HOLD, ParkingLogicState.EXIT_RIGHT,
        ParkingLogicState.EXIT_STRAIGHT, ParkingLogicState.EXIT_DONE,
    ]
    out = capsys.readouterr().out
    assert "[parking_logic] SEARCH -> FORWARD_AFTER_DETECT (경과 0.10 s)" in out
    assert "[parking_logic] FORWARD_AFTER_DETECT -> STOP_PAUSE (경과 1.0" in out


def test_transition_log_can_be_turned_off(capsys) -> None:
    m = ParkingLogicMission(_cfg(log_transitions=False))
    m.step(_scan(4000.0), 0.0)
    m.step(_scan(1200.0), 0.1)
    assert m.state == ParkingLogicState.FORWARD_AFTER_DETECT
    assert "[parking_logic]" not in capsys.readouterr().out


def _run_to_done(m: ParkingLogicMission):
    t = 0.0
    m.step(_scan(4000.0), t)
    seen = [m.state]
    speeds = {}
    while m.state != ParkingLogicState.EXIT_DONE and t < 30:
        t += 0.05
        cmd = m.step(_scan(1200.0), t)
        speeds.setdefault(m.state, set()).add((cmd.steer, cmd.speed))
        if m.state != seen[-1]:
            seen.append(m.state)
    return seen, speeds


def test_exit_approach_runs_straight_before_right_turn(capsys) -> None:
    m = ParkingLogicMission(_cfg(exit_approach_s=0.6, exit_speed=120))
    seen, speeds = _run_to_done(m)
    i = seen.index(ParkingLogicState.PARK_HOLD)
    assert seen[i:] == [ParkingLogicState.PARK_HOLD, ParkingLogicState.EXIT_APPROACH,
                        ParkingLogicState.EXIT_RIGHT, ParkingLogicState.EXIT_STRAIGHT,
                        ParkingLogicState.EXIT_DONE]
    assert speeds[ParkingLogicState.EXIT_APPROACH] == {(0, 120)}
    assert speeds[ParkingLogicState.EXIT_RIGHT] == {(100, 120)}
    assert "[parking_logic] PARK_HOLD -> EXIT_APPROACH" in capsys.readouterr().out


def test_zero_exit_approach_and_straight_are_skipped() -> None:
    m = ParkingLogicMission(_cfg(exit_approach_s=0.0, exit_straight_s=0.0))
    seen, _ = _run_to_done(m)
    i = seen.index(ParkingLogicState.PARK_HOLD)
    assert seen[i:] == [ParkingLogicState.PARK_HOLD, ParkingLogicState.EXIT_RIGHT,
                        ParkingLogicState.EXIT_DONE]


def test_exit_straight_can_be_stopped_from_outside() -> None:
    m = ParkingLogicMission(_cfg(exit_straight_s=30.0))     # long cap: the camera ends it
    assert m.stop_exit_straight(0.0) is False               # not in EXIT_STRAIGHT yet
    t = 0.0
    m.step(_scan(4000.0), t)
    t += 0.1
    m.step(_scan(1200.0), t)
    while m.state != ParkingLogicState.EXIT_STRAIGHT and t < 30:
        t += 0.05
        m.step(_scan(1200.0), t)
    assert m.in_exit_straight
    t += 0.5
    cmd = m.step(_scan(1200.0), t)
    assert m.in_exit_straight and cmd.speed > 0             # still driving, cap not reached
    assert m.stop_exit_straight(t) is True
    assert m.state == ParkingLogicState.EXIT_DONE and m.exit_done
