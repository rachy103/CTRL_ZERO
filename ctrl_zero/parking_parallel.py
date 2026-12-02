"""Parallel-bay parking after the perpendicular exit: reverse in on the LEFT at an angle.

Starts from the stop pose of the perpendicular exit (car standing in the aisle
just before the OUT line, parallel bays on its left / behind-left).

Sequence (frame-driven, ``step(scan, now_s)`` once per frame -> DriveCommand):

1. ``START_PAUSE``       - stand still, wheels to the straight-reverse steer.
2. ``BACK_SEARCH``       - reverse straight until the first parked car on the LEFT is
                           where the entry has to start.  With ``corner_trigger_x_m``
                           set, that is "the car's front corner is this far behind the
                           LiDAR" (tracked scan by scan, moved by the lateral
                           correction); otherwise "nearest return in the side sector
                           <= ``side_detect_mm``".  That car is the front car of the
                           target bay in both obstacle layouts.  No car within
                           ``back_search_max_m`` -> ``ABORTED`` (stand still).
3. ``BACK_AFTER_DETECT`` - reverse straight ``after_detect_m`` further (fine trim, 0 = none).
4. ``ARC_PAUSE``         - stand still, wheels pre-turned to the arc steer.
5. ``ARC_IN``            - reverse at full left lock for ``arc_m``: the car turns to the
                           entry angle, tail toward the bay.
6. ``STRAIGHT_IN``       - straight reverse ``straight_in_m`` (+ lateral correction) along
                           that diagonal, into the bay (0 = skip).
7. ``ARC_ALIGN``         - stand still ``align_pause_s`` while the wheels go to the opposite
                           lock, then reverse ``align_arc_m`` at ``align_steer``: the car
                           straightens part of the way (e.g. 45 -> 22.5 deg).  0 = skip.
8. ``PARK_HOLD``         - parked: speed 0 for ``park_hold_s``.
9. ``EXIT_ALIGN`` / ``EXIT_STRAIGHT_OUT`` / ``EXIT_ARC``
                         - drive back out the way it came in: the same segments in
                           reverse order, same steer, same PWM magnitude forward, each
                           for exactly as long as it was DRIVEN on the way in (so an
                           entry cut short by the rear stop is retraced as far as it went).
10. ``EXIT_STRAIGHT``    - forward straight ``exit_straight_m`` across the OUT line.
11. ``DONE``             - stand still.

The rule judges tyre contact, so the car may stay at an angle in the bay.

Lateral correction: the entry must carry the rear axle a fixed depth past the
neighbour car's side, so a start further from the bays needs a longer way in.
``lateral_m`` is the perpendicular distance from the car's centreline to the
nearest point of that car::

    arc      = arc_m         + arc_gain_m_per_m      * (lateral_m - lateral_nominal_m)
    straight = straight_in_m + straight_gain_m_per_m * (lateral_m - lateral_nominal_m)

each clamped to its ``*_adjust_max_m``.

All lengths are metres; the caller supplies the estimated speed (m/s) of each
phase so the FSM can turn them into times.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum

import numpy as np

from ctrl_zero.control import DriveCommand
from ctrl_zero.lidar import min_distance_mm_in_ros_sector


class ParallelParkingState(Enum):
    START_PAUSE = 1
    BACK_SEARCH = 2
    BACK_AFTER_DETECT = 3
    ARC_PAUSE = 4
    ARC_IN = 5
    STRAIGHT_IN = 6
    ARC_ALIGN = 7
    PARK_HOLD = 8
    EXIT_ALIGN = 9
    EXIT_STRAIGHT_OUT = 10
    EXIT_ARC = 11
    EXIT_STRAIGHT = 12
    DONE = 13
    ABORTED = 14


@dataclass(frozen=True)
class ParallelParkingConfig:
    enabled: bool = True
    raw_angle_for_ros_zero_deg: float = 0.0     # rear-mounted, 180 deg rotated LiDAR
    min_valid_mm: float = 350.0                 # own body / adapter returns

    # LiDAR (ROS deg: forward 0, left +90, rear 180).
    # Side-sector trigger (used when corner_trigger_x_m is None).
    side_sector_ros_deg: tuple[float, float] = (110.0, 130.0)
    side_detect_mm: float = 1800.0
    # Corner trigger (preferred): start when the left car's front corner has come up
    # to this x in the LiDAR frame (m, negative = still behind).  None = use the
    # side sector above.  A start further from the bays needs a longer way in and
    # therefore an earlier start:  x = corner_trigger_x_m - corner_gain_m_per_m * (lateral - nominal).
    corner_trigger_x_m: float | None = None
    corner_gain_m_per_m: float = 0.0
    # Where returns count as "the car on the left": sideways (y) and along (x) window, metres.
    car_band_y_m: tuple[float, float] = (0.6, 1.9)
    car_band_x_m: tuple[float, float] = (-3.2, 0.6)
    # Safety while backing into the bay: something this close behind / right-behind
    # (the far car) -> stop and hold there.  0 = off.
    rear_sector_ros_deg: tuple[float, float] = (160.0, 240.0)
    rear_stop_mm: float = 0.0
    rear_min_valid_mm: float = 150.0   # own-body returns sit at ~100 mm; the stop must still see 150..350

    # Steering (+right / -left).
    back_steer: int = 0            # straight reverse
    arc_steer: int = -100          # entry arc: full left
    align_steer: int = 100         # straightening arc: full right
    forward_steer: int = 0         # straight forward (exit)

    # Speeds (+ forward / - reverse) and their estimated ground speeds (m/s).
    back_speed: int = -80
    arc_speed: int = -150
    exit_speed: int = 150          # final straight only; the retraced segments use the entry PWM
    back_mps: float = 0.227
    arc_mps: float = 0.447
    exit_mps: float = 0.447

    # Distances (m).
    back_search_max_m: float = 4.5
    after_detect_m: float = 0.0
    arc_m: float = 1.30
    straight_in_m: float = 1.12
    align_arc_m: float = 0.0
    exit_straight_m: float = 2.2

    # Lateral correction (see module doc).  ``arc_from_lateral`` switches every term.
    arc_from_lateral: bool = True
    lateral_nominal_m: float = 1.24
    arc_gain_m_per_m: float = 0.0
    arc_adjust_max_m: float = 0.3
    straight_gain_m_per_m: float = 1.41
    straight_adjust_max_m: float = 0.6
    lateral_valid_range_m: tuple[float, float] = (0.5, 1.8)

    # Pauses (s).
    start_pause_s: float = 1.0
    arc_pause_s: float = 1.0
    align_pause_s: float = 0.7     # stand still while the wheels swing to the other lock
    park_hold_s: float = 5.0

    log_transitions: bool = True


class ParallelParkingMission:
    """Frame-driven mission; call ``step(scan, now_s)`` once per frame."""

    def __init__(self, config: ParallelParkingConfig | None = None):
        self.config = config or ParallelParkingConfig()
        self.state = ParallelParkingState.START_PAUSE
        self.state_start_s: float | None = None
        self._elapsed = 0.0
        self.lateral_mm: float | None = None      # centreline -> nearest point of the left car
        self.arc_plan_m: float = self.config.arc_m
        self.straight_plan_m: float = self.config.straight_in_m
        self.arc_plan_src: str = "fixed"
        self.stopped_by_rear = False
        self.corner_x_at_trigger_m: float | None = None
        # How long each entry segment was actually driven (s): the exit retraces these.
        self.done_arc_s = 0.0
        self.done_straight_s = 0.0
        self.done_align_s = 0.0
        self._exit_straight_pause_s = 0.0

    # --- properties ---------------------------------------------------------
    @property
    def done(self) -> bool:
        return self.state in (ParallelParkingState.DONE, ParallelParkingState.ABORTED)

    @property
    def aborted(self) -> bool:
        return self.state == ParallelParkingState.ABORTED

    # --- frame step ---------------------------------------------------------
    def step(self, scan: np.ndarray | None, now_s: float | None = None) -> DriveCommand | None:
        if not self.config.enabled:
            return None
        now = time.monotonic() if now_s is None else float(now_s)
        if self.state_start_s is None:
            self.state_start_s = now
        elapsed = now - self.state_start_s
        self._elapsed = elapsed
        handler = {
            ParallelParkingState.START_PAUSE: self._start_pause,
            ParallelParkingState.BACK_SEARCH: self._back_search,
            ParallelParkingState.BACK_AFTER_DETECT: self._back_after_detect,
            ParallelParkingState.ARC_PAUSE: self._arc_pause,
            ParallelParkingState.ARC_IN: self._arc_in,
            ParallelParkingState.STRAIGHT_IN: self._straight_in,
            ParallelParkingState.ARC_ALIGN: self._arc_align,
            ParallelParkingState.PARK_HOLD: self._park_hold,
            ParallelParkingState.EXIT_ALIGN: self._exit_align,
            ParallelParkingState.EXIT_STRAIGHT_OUT: self._exit_straight_out,
            ParallelParkingState.EXIT_ARC: self._exit_arc,
            ParallelParkingState.EXIT_STRAIGHT: self._exit_straight,
            ParallelParkingState.DONE: self._stand_still,
            ParallelParkingState.ABORTED: self._stand_still,
        }[self.state]
        return handler(scan, now, elapsed)

    # --- sensing ------------------------------------------------------------
    def _sector_min_mm(self, scan, sector: tuple[float, float]) -> float:
        if scan is not None and self.config.min_valid_mm > 0.0 and len(scan):
            scan = np.asarray(scan)
            scan = scan[scan[:, 1] >= self.config.min_valid_mm]
        value = min_distance_mm_in_ros_sector(
            scan, sector[0], sector[1], self.config.raw_angle_for_ros_zero_deg
        )
        return float("inf") if value is None else value

    def _left_car(self, scan) -> tuple[float, float] | None:
        """(front_x_m, lateral_m) of the car on the left, or None.

        front_x is the 2nd most forward return inside the band (one stray point
        cannot fire the trigger); lateral is the smallest sideways distance."""
        cfg = self.config
        if scan is None or len(scan) == 0:
            return None
        scan = np.asarray(scan, dtype=float)
        d = scan[:, 1]
        ros = np.radians((cfg.raw_angle_for_ros_zero_deg - scan[:, 0]) % 360.0)
        x = d * np.cos(ros) / 1000.0
        y = d * np.sin(ros) / 1000.0
        m = (np.isfinite(d) & (d >= cfg.min_valid_mm)
             & (y >= cfg.car_band_y_m[0]) & (y <= cfg.car_band_y_m[1])
             & (x >= cfg.car_band_x_m[0]) & (x <= cfg.car_band_x_m[1]))
        if int(m.sum()) < 2:
            return None
        xs = np.sort(x[m])
        return float(xs[-2]), float(y[m].min())

    def _corner_trigger_x(self) -> float:
        cfg = self.config
        x = float(cfg.corner_trigger_x_m)
        if cfg.arc_from_lateral and self.lateral_mm is not None:
            lateral_m = self.lateral_mm / 1000.0
            lo, hi = cfg.lateral_valid_range_m
            if lo <= lateral_m <= hi:
                x -= cfg.corner_gain_m_per_m * (lateral_m - cfg.lateral_nominal_m)
        return x

    def _sector_lateral_mm(self, scan) -> float:
        """Smallest sideways distance |y| of the returns in the side sector that are
        within ``side_detect_mm`` (inf if none)."""
        cfg = self.config
        if scan is None or len(scan) == 0:
            return float("inf")
        scan = np.asarray(scan, dtype=float)
        d = scan[:, 1]
        ros = (cfg.raw_angle_for_ros_zero_deg - scan[:, 0]) % 360.0
        lo, hi = cfg.side_sector_ros_deg[0] % 360.0, cfg.side_sector_ros_deg[1] % 360.0
        in_sector = (ros >= lo) & (ros <= hi) if lo <= hi else ((ros >= lo) | (ros <= hi))
        m = np.isfinite(d) & (d >= cfg.min_valid_mm) & (d <= cfg.side_detect_mm) & in_sector
        if not m.any():
            return float("inf")
        return float(np.min(np.abs(d[m] * np.sin(np.radians(ros[m])))))

    def _track_lateral(self, scan) -> None:
        if self.config.corner_trigger_x_m is not None:
            car = self._left_car(scan)
            lat = float("inf") if car is None else car[1] * 1000.0
        else:
            lat = self._sector_lateral_mm(scan)
        if lat != float("inf") and (self.lateral_mm is None or lat < self.lateral_mm):
            self.lateral_mm = lat

    def _rear_blocked(self, scan) -> bool:
        cfg = self.config
        if cfg.rear_stop_mm <= 0.0 or scan is None or len(scan) == 0:
            return False
        scan = np.asarray(scan, dtype=float)
        scan = scan[scan[:, 1] >= cfg.rear_min_valid_mm]
        value = min_distance_mm_in_ros_sector(
            scan, cfg.rear_sector_ros_deg[0], cfg.rear_sector_ros_deg[1], cfg.raw_angle_for_ros_zero_deg
        )
        return value is not None and value <= cfg.rear_stop_mm

    # --- helpers ------------------------------------------------------------
    @staticmethod
    def _secs(distance_m: float, mps: float) -> float:
        return distance_m / mps if mps > 0.0 else 0.0

    def _enter(self, state: ParallelParkingState, now_s: float) -> None:
        if self.config.log_transitions:
            start = self.state_start_s if self.state_start_s is not None else now_s
            print(f"[parking_parallel] {self.state.name} -> {state.name} "
                  f"(경과 {now_s - start:.2f} s)", flush=True)
        self.state = state
        self.state_start_s = now_s

    def _plan_arc(self) -> None:
        cfg = self.config
        self.arc_plan_m, self.straight_plan_m, self.arc_plan_src = cfg.arc_m, cfg.straight_in_m, "fixed"
        if not cfg.arc_from_lateral or self.lateral_mm is None:
            return
        lateral_m = self.lateral_mm / 1000.0
        lo, hi = cfg.lateral_valid_range_m
        if not lo <= lateral_m <= hi:
            return
        err = lateral_m - cfg.lateral_nominal_m
        d_arc = max(-cfg.arc_adjust_max_m, min(cfg.arc_adjust_max_m, cfg.arc_gain_m_per_m * err))
        d_str = max(-cfg.straight_adjust_max_m, min(cfg.straight_adjust_max_m, cfg.straight_gain_m_per_m * err))
        self.arc_plan_m = max(0.0, cfg.arc_m + d_arc)
        self.straight_plan_m = max(0.0, cfg.straight_in_m + d_str) if cfg.straight_in_m > 0.0 else 0.0
        self.arc_plan_src = (f"lidar lateral {lateral_m:.2f} m "
                             f"(arc {d_arc:+.2f} m, straight {d_str:+.2f} m)")

    def _park(self, now_s: float, reason: str) -> DriveCommand:
        self._enter(ParallelParkingState.PARK_HOLD, now_s)
        return DriveCommand(0, 0, reason)

    def _rear_stop(self, now_s: float) -> DriveCommand:
        self.stopped_by_rear = True
        return self._park(now_s, "parking_parallel_rear_stop")

    # --- entry --------------------------------------------------------------
    def _start_pause(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        cfg = self.config
        if elapsed >= cfg.start_pause_s:
            self._enter(ParallelParkingState.BACK_SEARCH, now_s)
            return DriveCommand(cfg.back_steer, cfg.back_speed, "parking_parallel_back_search")
        return DriveCommand(cfg.back_steer, 0, "parking_parallel_start_pause")

    def _back_search(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        cfg = self.config
        if cfg.corner_trigger_x_m is not None:
            self._track_lateral(scan)
            car = self._left_car(scan)
            found = car is not None and car[0] >= self._corner_trigger_x()
            if found:
                self.corner_x_at_trigger_m = car[0]
        else:
            found = self._sector_min_mm(scan, cfg.side_sector_ros_deg) <= cfg.side_detect_mm
            if found:
                self._track_lateral(scan)
        if found:
            self._enter(ParallelParkingState.BACK_AFTER_DETECT, now_s)
            return DriveCommand(cfg.back_steer, cfg.back_speed, "parking_parallel_back_after_detect")
        if elapsed >= self._secs(cfg.back_search_max_m, cfg.back_mps):
            self._enter(ParallelParkingState.ABORTED, now_s)
            return DriveCommand(0, 0, "parking_parallel_aborted_no_car")
        return DriveCommand(cfg.back_steer, cfg.back_speed, "parking_parallel_back_search")

    def _back_after_detect(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        cfg = self.config
        self._track_lateral(scan)
        if elapsed >= self._secs(cfg.after_detect_m, cfg.back_mps):
            self._plan_arc()
            self._enter(ParallelParkingState.ARC_PAUSE, now_s)
            return DriveCommand(cfg.arc_steer, 0, "parking_parallel_arc_pause")
        return DriveCommand(cfg.back_steer, cfg.back_speed, "parking_parallel_back_after_detect")

    def _arc_pause(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        cfg = self.config
        if elapsed >= cfg.arc_pause_s:
            self._enter(ParallelParkingState.ARC_IN, now_s)
            return DriveCommand(cfg.arc_steer, cfg.arc_speed, "parking_parallel_arc_in")
        return DriveCommand(cfg.arc_steer, 0, "parking_parallel_arc_pause")

    def _after_straight(self, now_s: float) -> DriveCommand:
        """Straight part finished (or skipped): straighten with the other lock, or park."""
        cfg = self.config
        if cfg.align_arc_m > 0.0:
            self._enter(ParallelParkingState.ARC_ALIGN, now_s)
            return DriveCommand(cfg.align_steer, 0, "parking_parallel_align_pause")
        return self._park(now_s, "parking_parallel_park_hold")

    def _arc_in(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        cfg = self.config
        if self._rear_blocked(scan):
            self.done_arc_s = elapsed
            return self._rear_stop(now_s)
        if elapsed >= self._secs(self.arc_plan_m, cfg.arc_mps):
            self.done_arc_s = elapsed
            if self.straight_plan_m <= 0.0:
                return self._after_straight(now_s)
            self._enter(ParallelParkingState.STRAIGHT_IN, now_s)
            return DriveCommand(cfg.back_steer, cfg.back_speed, "parking_parallel_straight_in")
        return DriveCommand(cfg.arc_steer, cfg.arc_speed, "parking_parallel_arc_in")

    def _straight_in(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        cfg = self.config
        if self._rear_blocked(scan):
            self.done_straight_s = elapsed
            return self._rear_stop(now_s)
        if elapsed >= self._secs(self.straight_plan_m, cfg.back_mps):
            self.done_straight_s = elapsed
            return self._after_straight(now_s)
        return DriveCommand(cfg.back_steer, cfg.back_speed, "parking_parallel_straight_in")

    def _arc_align(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        cfg = self.config
        moved = elapsed - cfg.align_pause_s
        if moved < 0.0:                       # wheels swing to the other lock while standing
            return DriveCommand(cfg.align_steer, 0, "parking_parallel_align_pause")
        if self._rear_blocked(scan):
            self.done_align_s = moved
            return self._rear_stop(now_s)
        if moved >= self._secs(cfg.align_arc_m, cfg.arc_mps):
            self.done_align_s = moved
            return self._park(now_s, "parking_parallel_park_hold")
        return DriveCommand(cfg.align_steer, cfg.arc_speed, "parking_parallel_arc_align")

    # --- parked, then back out the way it came in -----------------------------
    def _first_exit_steer(self) -> int:
        cfg = self.config
        if self.done_align_s > 0.0:
            return cfg.align_steer
        if self.done_straight_s > 0.0:
            return cfg.forward_steer
        return cfg.arc_steer

    def _start_exit(self, now_s: float) -> DriveCommand:
        cfg = self.config
        if self.done_align_s > 0.0:
            self._enter(ParallelParkingState.EXIT_ALIGN, now_s)
            return DriveCommand(cfg.align_steer, abs(cfg.arc_speed), "parking_parallel_exit_align")
        return self._after_exit_align(now_s, pause=False)

    def _after_exit_align(self, now_s: float, pause: bool) -> DriveCommand:
        cfg = self.config
        self._exit_straight_pause_s = cfg.align_pause_s if pause else 0.0
        if self.done_straight_s > 0.0:
            self._enter(ParallelParkingState.EXIT_STRAIGHT_OUT, now_s)
            return DriveCommand(cfg.forward_steer, 0 if pause else abs(cfg.back_speed),
                                "parking_parallel_exit_straight_out")
        return self._enter_exit_arc(now_s)

    def _enter_exit_arc(self, now_s: float) -> DriveCommand:
        cfg = self.config
        if self.done_arc_s > 0.0:
            self._enter(ParallelParkingState.EXIT_ARC, now_s)
            return DriveCommand(cfg.arc_steer, abs(cfg.arc_speed), "parking_parallel_exit_arc")
        return self._enter_exit_straight(now_s)

    def _enter_exit_straight(self, now_s: float) -> DriveCommand:
        cfg = self.config
        if cfg.exit_straight_m <= 0.0:
            self._enter(ParallelParkingState.DONE, now_s)
            return DriveCommand(0, 0, "parking_parallel_done")
        self._enter(ParallelParkingState.EXIT_STRAIGHT, now_s)
        return DriveCommand(cfg.forward_steer, cfg.exit_speed, "parking_parallel_exit_straight")

    def _park_hold(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        cfg = self.config
        if elapsed >= cfg.park_hold_s:
            return self._start_exit(now_s)
        # hold with the wheels already at the first exit steer
        return DriveCommand(self._first_exit_steer(), 0, "parking_parallel_park_hold")

    def _exit_align(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        cfg = self.config
        if elapsed >= self.done_align_s:
            return self._after_exit_align(now_s, pause=True)
        return DriveCommand(cfg.align_steer, abs(cfg.arc_speed), "parking_parallel_exit_align")

    def _exit_straight_out(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        cfg = self.config
        moved = elapsed - self._exit_straight_pause_s
        if moved < 0.0:                       # wheels back to straight while standing
            return DriveCommand(cfg.forward_steer, 0, "parking_parallel_exit_straight_pause")
        if moved >= self.done_straight_s:
            return self._enter_exit_arc(now_s)
        return DriveCommand(cfg.forward_steer, abs(cfg.back_speed), "parking_parallel_exit_straight_out")

    def _exit_arc(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        cfg = self.config
        if elapsed >= self.done_arc_s:
            return self._enter_exit_straight(now_s)
        return DriveCommand(cfg.arc_steer, abs(cfg.arc_speed), "parking_parallel_exit_arc")

    def _exit_straight(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        cfg = self.config
        if elapsed >= self._secs(cfg.exit_straight_m, cfg.exit_mps):
            self._enter(ParallelParkingState.DONE, now_s)
            return DriveCommand(0, 0, "parking_parallel_done")
        return DriveCommand(cfg.forward_steer, cfg.exit_speed, "parking_parallel_exit_straight")

    def _stand_still(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        reason = "parking_parallel_aborted" if self.state == ParallelParkingState.ABORTED else "parking_parallel_done"
        return DriveCommand(0, 0, reason)
