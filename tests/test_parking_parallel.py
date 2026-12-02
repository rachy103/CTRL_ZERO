"""parking_parallel FSM: diagonal reverse-in on the left, then back out."""
from __future__ import annotations

import numpy as np
import pytest

from ctrl_zero.parking_parallel import (
    ParallelParkingConfig,
    ParallelParkingMission,
    ParallelParkingState as S,
)


def _scan(left_mm: float | None = None, rear_mm: float | None = None) -> np.ndarray:
    # raw zero 0 (rear-mounted LiDAR): ROS = -raw  ->  left abeam ROS 90 = raw 270, rear ROS 180 = raw 180
    rows = [[0.0, 9000.0]]
    if left_mm is not None:
        rows.append([270.0, left_mm])
    if rear_mm is not None:
        rows.append([180.0, rear_mm])
    return np.array(rows, dtype=np.float32)


def _cfg(**kw) -> ParallelParkingConfig:
    base = dict(start_pause_s=0.5, arc_pause_s=0.5, park_hold_s=1.0,
                back_mps=0.25, arc_mps=0.5, exit_mps=0.5,
                back_search_max_m=2.0, after_detect_m=0.5, arc_m=2.0, straight_in_m=0.0,
                exit_straight_m=1.0, lateral_nominal_m=1.0, arc_gain_m_per_m=1.0,
                arc_adjust_max_m=0.3, straight_gain_m_per_m=0.0,
                side_sector_ros_deg=(80.0, 100.0), log_transitions=False)
    base.update(kw)
    return ParallelParkingConfig(**base)


def _run(m: ParallelParkingMission, scan_for, t_end: float = 60.0, dt: float = 0.05):
    """Step until done; returns [(state, t_enter, steer, speed)] per visited state."""
    t, seen = 0.0, []
    while t < t_end:
        cmd = m.step(scan_for(m, t), t)
        if not seen or seen[-1][0] != m.state:
            seen.append((m.state, t, cmd.steer, cmd.speed))
        if m.done:
            break
        t += dt
    return seen


def test_full_sequence_enters_on_the_left_and_backs_out_the_same_way() -> None:
    m = ParallelParkingMission(_cfg())
    # the neighbour car appears on the left 2 s after the start, 1.0 m away (= nominal)
    seen = _run(m, lambda mm, t: _scan(left_mm=1000.0 if t >= 2.0 else None))
    order = [s for s, *_ in seen]
    assert order == [S.START_PAUSE, S.BACK_SEARCH, S.BACK_AFTER_DETECT, S.ARC_PAUSE, S.ARC_IN,
                     S.PARK_HOLD, S.EXIT_ARC, S.EXIT_STRAIGHT, S.DONE]
    by = {s: (t, steer, speed) for s, t, steer, speed in seen}
    assert by[S.BACK_SEARCH][1:] == (0, -80)                 # straight reverse
    assert by[S.ARC_IN][1:] == (-100, -150)                  # full LEFT, reverse
    assert by[S.EXIT_ARC][1:] == (-100, 150)                 # same lock, forward
    assert by[S.EXIT_STRAIGHT][1:] == (0, 150)
    assert by[S.DONE][2] == 0
    # timing = distance / estimated speed
    assert by[S.ARC_PAUSE][0] - by[S.BACK_AFTER_DETECT][0] == pytest.approx(0.5 / 0.25, abs=0.11)
    assert by[S.PARK_HOLD][0] - by[S.ARC_IN][0] == pytest.approx(2.0 / 0.5, abs=0.11)
    assert by[S.EXIT_STRAIGHT][0] - by[S.EXIT_ARC][0] == pytest.approx(2.0 / 0.5, abs=0.11)
    assert m.arc_plan_m == pytest.approx(2.0)


def test_arc_grows_when_the_car_is_further_from_the_bays_and_is_clamped() -> None:
    m = ParallelParkingMission(_cfg())
    _run(m, lambda mm, t: _scan(left_mm=1200.0 if t >= 1.0 else None), t_end=6.0)
    assert m.lateral_mm == pytest.approx(1200.0)
    assert m.arc_plan_m == pytest.approx(2.2)                # +0.2 m lateral -> +0.2 m arc
    m = ParallelParkingMission(_cfg())
    _run(m, lambda mm, t: _scan(left_mm=1700.0 if t >= 1.0 else None), t_end=6.0)
    assert m.arc_plan_m == pytest.approx(2.3)                # clamped at +0.3 m
    m = ParallelParkingMission(_cfg(arc_from_lateral=False))
    _run(m, lambda mm, t: _scan(left_mm=1200.0 if t >= 1.0 else None), t_end=6.0)
    assert m.arc_plan_m == pytest.approx(2.0)


def test_exit_arc_mirrors_the_corrected_entry_arc() -> None:
    m = ParallelParkingMission(_cfg())
    seen = _run(m, lambda mm, t: _scan(left_mm=1200.0 if t >= 1.0 else None))
    by = {s: t for s, t, *_ in seen}
    assert by[S.EXIT_STRAIGHT] - by[S.EXIT_ARC] == pytest.approx(2.2 / 0.5, abs=0.11)


def test_aborts_and_stands_still_when_no_car_is_found() -> None:
    m = ParallelParkingMission(_cfg())
    seen = _run(m, lambda mm, t: _scan())
    assert [s for s, *_ in seen] == [S.START_PAUSE, S.BACK_SEARCH, S.ABORTED]
    assert m.aborted and m.done
    assert m.step(_scan(), 99.0).speed == 0
    # searched for back_search_max_m at the estimated reverse speed
    assert seen[2][1] - seen[1][1] == pytest.approx(2.0 / 0.25, abs=0.11)


def test_own_body_returns_do_not_count_as_a_car() -> None:
    m = ParallelParkingMission(_cfg())
    seen = _run(m, lambda mm, t: _scan(left_mm=200.0))       # < min_valid_mm
    assert S.BACK_AFTER_DETECT not in [s for s, *_ in seen]


def test_rear_stop_parks_early_and_exit_skips_the_straight_out() -> None:
    m = ParallelParkingMission(_cfg(rear_stop_mm=450.0, straight_in_m=0.5))

    def scan_for(mm, t):
        rear = 400.0 if mm.state == S.ARC_IN and mm._elapsed > 1.0 else None
        return _scan(left_mm=1000.0 if t >= 1.0 else None, rear_mm=rear)

    seen = _run(m, scan_for)
    order = [s for s, *_ in seen]
    assert S.STRAIGHT_IN not in order and S.EXIT_STRAIGHT_OUT not in order
    assert order[order.index(S.ARC_IN) + 1] == S.PARK_HOLD and m.stopped_by_rear


def test_straight_in_is_mirrored_on_the_way_out() -> None:
    m = ParallelParkingMission(_cfg(straight_in_m=0.5))
    seen = _run(m, lambda mm, t: _scan(left_mm=1000.0 if t >= 1.0 else None))
    order = [s for s, *_ in seen]
    assert order[order.index(S.ARC_IN) + 1: order.index(S.ARC_IN) + 5] == [
        S.STRAIGHT_IN, S.PARK_HOLD, S.EXIT_STRAIGHT_OUT, S.EXIT_ARC]


def test_straight_in_takes_the_lateral_correction_for_a_diagonal_entry() -> None:
    m = ParallelParkingMission(_cfg(arc_gain_m_per_m=0.0, straight_gain_m_per_m=1.41,
                                    straight_in_m=1.0, straight_adjust_max_m=0.4))
    seen = _run(m, lambda mm, t: _scan(left_mm=1200.0 if t >= 1.0 else None))
    assert m.arc_plan_m == pytest.approx(2.0)                      # arc untouched
    assert m.straight_plan_m == pytest.approx(1.0 + 1.41 * 0.2)    # 20 cm further out
    by = {s_: t for s_, t, *_ in seen}
    assert by[S.PARK_HOLD] - by[S.STRAIGHT_IN] == pytest.approx(m.straight_plan_m / 0.25, abs=0.11)
    # the exit retraces the straight for as long as it was driven in (same PWM, forward)
    assert by[S.EXIT_ARC] - by[S.EXIT_STRAIGHT_OUT] == pytest.approx(m.straight_plan_m / 0.25, abs=0.11)


def test_lateral_is_the_sideways_distance_not_the_slant_range() -> None:
    m = ParallelParkingMission(_cfg(side_sector_ros_deg=(110.0, 130.0)))
    # raw zero 0: ROS 120 = raw 240.  1400 mm at 30 deg behind abeam is 1212 mm to the side.
    scan = np.array([[0.0, 9000.0], [240.0, 1400.0]], dtype=np.float32)
    _run(m, lambda mm, t: scan if t >= 1.0 else _scan(), t_end=4.0)
    assert m.lateral_mm == pytest.approx(1400.0 * np.sin(np.radians(120.0)), abs=1.0)


def test_default_sector_looks_behind_left_so_abeam_returns_do_not_trigger() -> None:
    m = ParallelParkingMission(ParallelParkingConfig(start_pause_s=0.1, log_transitions=False))
    t = 0.0
    while t < 2.0:
        m.step(_scan(left_mm=1000.0), t)                           # ROS 90: outside 110..130
        t += 0.05
    assert m.state == S.BACK_SEARCH


def _car_scan(front_x: float, lateral: float, n: int = 6) -> np.ndarray:
    """Left car as n points along its side, front corner at (front_x, lateral) in the LiDAR frame."""
    rows = [[0.0, 9000.0]]
    for k in range(n):
        x, y = front_x - 0.1 * k, lateral
        rows.append([(-np.degrees(np.arctan2(y, x))) % 360.0, 1000.0 * np.hypot(x, y)])
    return np.array(rows, dtype=np.float32)


def test_corner_trigger_starts_when_the_front_corner_reaches_the_set_position() -> None:
    cfg = _cfg(corner_trigger_x_m=-1.0, corner_gain_m_per_m=0.0, after_detect_m=0.0)
    m = ParallelParkingMission(cfg)
    # the car reverses at 0.25 m/s: the corner comes up from -2.0 m
    seen = _run(m, lambda mm, t: _car_scan(-2.0 + 0.25 * max(0.0, t - 0.5), 1.0), t_end=8.0)
    by = {s_: t for s_, t, *_ in seen}
    # trigger uses the 2nd most forward point (0.1 m behind the corner): corner at -0.9 -> t = 0.5 + 1.1/0.25
    assert by[S.BACK_AFTER_DETECT] == pytest.approx(0.5 + 1.1 / 0.25, abs=0.11)
    assert m.corner_x_at_trigger_m == pytest.approx(-1.0, abs=0.02)
    assert m.lateral_mm == pytest.approx(1000.0, abs=1.0)


def test_one_stray_point_does_not_fire_the_corner_trigger() -> None:
    m = ParallelParkingMission(_cfg(corner_trigger_x_m=-1.0))
    stray = np.array([[0.0, 9000.0], [(-np.degrees(np.arctan2(1.0, -0.2))) % 360.0, 1000.0 * np.hypot(0.2, 1.0)]],
                     dtype=np.float32)
    seen = _run(m, lambda mm, t: stray, t_end=3.0)
    assert S.BACK_AFTER_DETECT not in [s_ for s_, *_ in seen]


def test_further_from_the_bays_starts_earlier_and_goes_in_longer() -> None:
    kw = dict(corner_trigger_x_m=-1.0, corner_gain_m_per_m=1.73, arc_gain_m_per_m=0.0,
              straight_gain_m_per_m=2.0, straight_in_m=2.0, straight_adjust_max_m=0.6, after_detect_m=0.0)
    near, far = ParallelParkingMission(_cfg(**kw)), ParallelParkingMission(_cfg(**kw))
    a = {s_: t for s_, t, *_ in _run(near, lambda mm, t: _car_scan(-2.0 + 0.25 * max(0.0, t - 0.5), 1.0), t_end=9.0)}
    b = {s_: t for s_, t, *_ in _run(far, lambda mm, t: _car_scan(-2.0 + 0.25 * max(0.0, t - 0.5), 1.2), t_end=9.0)}
    # 0.2 m further out: start 0.2 * 1.73 = 0.35 m earlier (1.4 s at 0.25 m/s), straight 0.4 m longer
    assert a[S.BACK_AFTER_DETECT] - b[S.BACK_AFTER_DETECT] == pytest.approx(0.346 / 0.25, abs=0.25)
    assert near.straight_plan_m == pytest.approx(2.0) and far.straight_plan_m == pytest.approx(2.4)


def _cmds(m, scan_for, t_end=80.0, dt=0.05):
    """Every command with its state, until done."""
    t, out = 0.0, []
    while t < t_end:
        cmd = m.step(scan_for(m, t), t)
        out.append((t, m.state, cmd.steer, cmd.speed))
        if m.done:
            break
        t += dt
    return out


def _moving_time(cmds, state):
    ts = [t for t, s_, _st, sp in cmds if s_ == state and sp != 0]
    return (ts[-1] - ts[0] + 0.05) if ts else 0.0


def test_right_lock_arc_straightens_after_the_straight_and_exit_retraces_everything() -> None:
    m = ParallelParkingMission(_cfg(straight_in_m=1.0, align_arc_m=0.5, align_pause_s=0.5))
    cmds = _cmds(m, lambda mm, t: _scan(left_mm=1000.0 if t >= 1.0 else None))
    order = []
    for _t, s_, *_ in cmds:
        if not order or order[-1] != s_:
            order.append(s_)
    i = order.index(S.ARC_IN)
    assert order[i:i + 8] == [S.ARC_IN, S.STRAIGHT_IN, S.ARC_ALIGN, S.PARK_HOLD,
                              S.EXIT_ALIGN, S.EXIT_STRAIGHT_OUT, S.EXIT_ARC, S.EXIT_STRAIGHT]
    # ARC_ALIGN: first stands still with the wheels at full RIGHT, then reverses
    align = [(st, sp) for _t, s_, st, sp in cmds if s_ == S.ARC_ALIGN]
    assert align[0] == (100, 0) and align[-1] == (100, -150)
    # same steer, same PWM magnitude forward, same driving time on the way out
    for inn, out, steer, pwm in ((S.ARC_ALIGN, S.EXIT_ALIGN, 100, 150), (S.STRAIGHT_IN, S.EXIT_STRAIGHT_OUT, 0, 80),
                                 (S.ARC_IN, S.EXIT_ARC, -100, 150)):
        moving = [(st, sp) for _t, s_, st, sp in cmds if s_ == out and sp != 0]
        assert moving and all(c == (steer, pwm) for c in moving), out
        assert _moving_time(cmds, out) == pytest.approx(_moving_time(cmds, inn), abs=0.11), out
    assert _moving_time(cmds, S.ARC_ALIGN) == pytest.approx(0.5 / 0.5, abs=0.11)


def test_exit_retraces_only_what_was_driven_when_the_rear_stop_cuts_the_straight() -> None:
    m = ParallelParkingMission(_cfg(rear_stop_mm=450.0, straight_in_m=1.0, align_arc_m=0.5))

    def scan_for(mm, t):
        rear = 400.0 if mm.state == S.STRAIGHT_IN and t - mm.state_start_s > 1.5 else None
        return _scan(left_mm=1000.0 if t >= 1.0 else None, rear_mm=rear)

    cmds = _cmds(m, scan_for)
    order = []
    for _t, s_, *_ in cmds:
        if not order or order[-1] != s_:
            order.append(s_)
    i = order.index(S.STRAIGHT_IN)
    # stopped in the straight: no straightening arc, and the exit drives that partial straight back
    assert order[i:i + 5] == [S.STRAIGHT_IN, S.PARK_HOLD, S.EXIT_STRAIGHT_OUT, S.EXIT_ARC, S.EXIT_STRAIGHT]
    assert m.stopped_by_rear and m.done_straight_s == pytest.approx(1.5, abs=0.11)
    assert _moving_time(cmds, S.EXIT_STRAIGHT_OUT) == pytest.approx(1.5, abs=0.11)
    assert _moving_time(cmds, S.EXIT_ARC) == pytest.approx(_moving_time(cmds, S.ARC_IN), abs=0.11)
