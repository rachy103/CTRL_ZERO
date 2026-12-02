"""--mode parking_logic: single right-lock reverse into a perpendicular bay.

Sequence (all times/speeds/steers live in :class:`ParkingLogicConfig`; the main
program converts the distance-based tuning constants into these times):

1. ``SEARCH``               - drive straight; the right abeam LiDAR sector sees the
                              FIRST parked car (nearest return <= ``search_detect_mm``).
2. ``FORWARD_AFTER_DETECT`` - keep driving straight (``forward_after_detect_speed``,
                              ``forward_after_detect_s``) to the stop point, so that one
                              90 deg reverse arc ends on the target bay's centre line.
                              Meanwhile the smallest right-sector range is recorded:
                              that is the lateral distance to the parked cars' front
                              face, used to size the final straight reverse.
3. ``STOP_PAUSE``           - stand still; wheels are pre-turned to the arc steer.
4. ``ARC_BACK``             - reverse at full right lock for ``arc_back_s`` (~90 deg):
                              the tail swings straight into the bay.
5. ``STRAIGHT_BACK``        - steering back to straight, reverse straight to the
                              parking depth (distance from the LiDAR lateral, or the
                              fixed fallback), so the body ends square in the bay.
6. ``PARK_HOLD``            - parked: speed 0, steer 0 for ``park_hold_s`` (5 s),
                              timed by elapsed time (no blocking sleep).
7. ``EXIT_APPROACH``        - steer straight and drive forward ``exit_approach_s`` out
                              of the bay first, so the right turn starts deeper in the
                              aisle and ends closer to the far (left) aisle line.
                              Skipped when ``exit_approach_s`` is 0.
8. ``EXIT_RIGHT``           - steer right and drive forward, turning the body toward
                              the exit (right, ~90 deg).
9. ``EXIT_STRAIGHT``        - steering back to straight, drive forward to the exit.
                              Skipped when ``exit_straight_s`` is 0.
10. ``EXIT_DONE``           - exit finished; the main loop hands over to normal
                              driving (``exit_done`` is True).

There is no forward correction move after the reverse arc: driving forward there
would cross the horizontal parking lines in front of the car.

Same frame-driven contract as the other parking missions:
``step(scan, now_s)`` once per frame -> :class:`~ctrl_zero.control.DriveCommand`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum

import numpy as np

from ctrl_zero.control import DriveCommand
from ctrl_zero.lidar import min_distance_mm_in_ros_sector


class ParkingLogicState(Enum):
    SEARCH = 1
    FORWARD_AFTER_DETECT = 2
    STOP_PAUSE = 3
    ARC_BACK = 4
    STRAIGHT_BACK = 5
    PARK_HOLD = 6
    EXIT_APPROACH = 7
    EXIT_RIGHT = 8
    EXIT_STRAIGHT = 9
    EXIT_DONE = 10


@dataclass(frozen=True)
class ParkingLogicConfig:
    enabled: bool = True
    raw_angle_for_ros_zero_deg: float = 180.0

    # LiDAR (ROS deg: forward=0, left=+90, right=-90/270).
    search_sector_ros_deg: tuple[float, float] = (270.0, 275.0)
    search_detect_mm: float = 2500.0   # first car: nearest return within this
    detect_hold_s: float = 0.0         # first-car debounce (0 = immediate)
    # SEARCH starts by driving blind for this long: LiDAR is ignored so a wall
    # or person beside the start position is not mistaken for the first car.
    search_ignore_s: float = 0.0
    # Returns nearer than this are dropped before every sector check (sensor
    # adapter / own-body hits when the LiDAR sits on the rear bumper).
    min_valid_mm: float = 0.0
    # --drive-only: stay in SEARCH (same speed + camera guide) and never park,
    # e.g. to record what the LiDAR sees along the bays.  After
    # ``search_only_max_s`` (0 = never) the car stops and stays stopped.
    search_only: bool = False
    search_only_max_s: float = 0.0

    # Steering (+right / -left).
    straight_steer: int = 0
    # Steering for the FORWARD exit straights (EXIT_APPROACH / EXIT_STRAIGHT / EXIT_DONE).
    # Forward driving needs the same trim as the search straight; reverse keeps straight_steer.
    exit_straight_steer: int = 0
    # Steering for the initial forward straight (SEARCH + FORWARD_AFTER_DETECT).
    search_steer: int = 0
    arc_steer: int = 100               # ARC_BACK steer (+100 = full right)

    # Speeds (+ forward / - reverse).
    search_speed: int = 150
    # FORWARD_AFTER_DETECT speed (first car seen -> stop point).  main.py sets it
    # from PARKING_LOGIC_FORWARD_AFTER_DETECT_SPEED (default = search speed) and
    # sizes forward_after_detect_s from the same speed, so the distance holds.
    forward_after_detect_speed: int = 150
    arc_speed: int = -150
    straight_back_speed: int = -80

    # Durations (seconds).
    forward_after_detect_s: float = 6.8   # first-car detection -> stop point
    stop_pause_s: float = 1.0             # stand still, wheels pre-turned
    arc_back_s: float = 6.5               # full-right reverse (~90 deg)
    straight_back_s: float = 0.9          # fallback straight reverse

    # Straight reverse sized from the LiDAR lateral (see module doc).
    # straight_back_m = park_depth_m - (arc_lateral_shift_m - lateral_m)
    straight_back_from_lidar: bool = True
    park_depth_m: float = 0.82            # rear-axle depth past the parked cars' face
    arc_lateral_shift_m: float = 1.847    # rear-axle shift toward the bays in ARC_BACK
    straight_back_mps: float = 0.227      # straight_back_speed in m/s
    lateral_valid_range_m: tuple[float, float] = (0.4, 2.5)
    straight_back_max_s: float = 6.0      # hard cap on the straight reverse

    # After parking.
    park_hold_s: float = 5.0              # PARK_HOLD: speed 0, steer 0
    # Print "[parking_logic] PREV -> NEXT (경과 x.xx s)" on every state change.
    log_transitions: bool = True
    exit_right_steer: int = 100           # EXIT_RIGHT steer (+100 = full right)
    exit_speed: int = 150                 # EXIT_APPROACH / EXIT_RIGHT / EXIT_STRAIGHT PWM
    exit_approach_s: float = 0.0          # EXIT_APPROACH straight before the turn (0 = skip)
    exit_right_s: float = 6.5             # EXIT_RIGHT duration (~90 deg)
    exit_straight_s: float = 3.4          # EXIT_STRAIGHT duration


class ParkingLogicMission:
    """Frame-driven mission; call ``step(scan, now_s)`` once per frame."""

    def __init__(self, config: ParkingLogicConfig | None = None):
        self.config = config or ParkingLogicConfig()
        self.state = ParkingLogicState.SEARCH
        self.state_start_s: float | None = None
        self._detect_since: float | None = None
        self._elapsed = 0.0  # time in the current state, for the phase properties
        # Smallest right-sector range seen while passing the first car (mm).
        self.lateral_mm: float | None = None
        self.straight_back_plan_s: float = self.config.straight_back_s
        self.straight_back_plan_src: str = "fixed"

    # --- properties used by the main loop -----------------------------------
    @property
    def done(self) -> bool:
        return self.state == ParkingLogicState.EXIT_DONE

    @property
    def exit_done(self) -> bool:
        """Parking + exit finished: the caller should resume normal driving."""
        return self.state == ParkingLogicState.EXIT_DONE

    @property
    def in_initial_straight(self) -> bool:
        # SEARCH: driving straight looking for the first car — the phase where the
        # vanishing-point guide may hold heading instead of the open-loop steer.
        return self.state == ParkingLogicState.SEARCH

    # The rear-camera line-follow reverse no longer exists in this sequence.
    # These stay so the main loop's camera pipeline simply never activates.
    @property
    def in_line_follow(self) -> bool:
        return False

    @property
    def line_follow_camera_active(self) -> bool:
        return False

    def stop_line_follow(self, now_s: float | None = None) -> bool:
        return False

    @property
    def in_exit_straight(self) -> bool:
        return self.state == ParkingLogicState.EXIT_STRAIGHT

    def stop_exit_straight(self, now_s: float | None = None) -> bool:
        """End EXIT_STRAIGHT from outside (front-camera stop line seen).

        ``exit_straight_s`` stays as the timeout when nothing ends it earlier.
        """
        if self.state != ParkingLogicState.EXIT_STRAIGHT:
            return False
        now = time.monotonic() if now_s is None else float(now_s)
        self._enter(ParkingLogicState.EXIT_DONE, now)
        return True

    # --- frame step ---------------------------------------------------------
    def step(
        self, scan: np.ndarray | None, now_s: float | None = None
    ) -> DriveCommand | None:
        if not self.config.enabled:
            return None
        now = time.monotonic() if now_s is None else float(now_s)
        if self.state_start_s is None:
            self.state_start_s = now
        elapsed = now - self.state_start_s
        self._elapsed = elapsed
        handler = {
            ParkingLogicState.SEARCH: self._search,
            ParkingLogicState.FORWARD_AFTER_DETECT: self._forward_after_detect,
            ParkingLogicState.STOP_PAUSE: self._stop_pause,
            ParkingLogicState.ARC_BACK: self._arc_back,
            ParkingLogicState.STRAIGHT_BACK: self._straight_back,
            ParkingLogicState.PARK_HOLD: self._park_hold,
            ParkingLogicState.EXIT_APPROACH: self._exit_approach,
            ParkingLogicState.EXIT_RIGHT: self._exit_right,
            ParkingLogicState.EXIT_STRAIGHT: self._exit_straight,
            ParkingLogicState.EXIT_DONE: self._exit_done,
        }[self.state]
        return handler(scan, now, elapsed)

    # --- sensing -----------------------------------------------------------
    def _sector_min_mm(self, scan, sector: tuple[float, float]) -> float:
        if scan is not None and self.config.min_valid_mm > 0.0 and len(scan):
            scan = np.asarray(scan)
            scan = scan[scan[:, 1] >= self.config.min_valid_mm]
        value = min_distance_mm_in_ros_sector(
            scan, sector[0], sector[1], self.config.raw_angle_for_ros_zero_deg
        )
        return float("inf") if value is None else value

    def _track_lateral(self, dist_mm: float) -> None:
        if dist_mm <= self.config.search_detect_mm:
            if self.lateral_mm is None or dist_mm < self.lateral_mm:
                self.lateral_mm = dist_mm

    def _plan_straight_back(self) -> None:
        cfg = self.config
        self.straight_back_plan_s = cfg.straight_back_s
        self.straight_back_plan_src = "fixed"
        if not cfg.straight_back_from_lidar or self.lateral_mm is None:
            return
        lateral_m = self.lateral_mm / 1000.0
        lo, hi = cfg.lateral_valid_range_m
        if not lo <= lateral_m <= hi or cfg.straight_back_mps <= 0.0:
            return
        straight_m = cfg.park_depth_m - (cfg.arc_lateral_shift_m - lateral_m)
        self.straight_back_plan_s = min(
            max(0.0, straight_m) / cfg.straight_back_mps, cfg.straight_back_max_s
        )
        self.straight_back_plan_src = f"lidar lateral {lateral_m:.2f} m"

    def _enter(self, state: ParkingLogicState, now_s: float) -> None:
        if self.config.log_transitions:
            start = self.state_start_s if self.state_start_s is not None else now_s
            print(f"[parking_logic] {self.state.name} -> {state.name} "
                  f"(경과 {now_s - start:.2f} s)", flush=True)
        self.state = state
        self.state_start_s = now_s

    # --- states ------------------------------------------------------------
    def _search(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        cfg = self.config
        if cfg.search_only:
            if cfg.search_only_max_s > 0.0 and elapsed >= cfg.search_only_max_s:
                return DriveCommand(cfg.search_steer, 0, "parking_logic_drive_only_end")
            return DriveCommand(cfg.search_steer, cfg.search_speed, "parking_logic_drive_only")
        if elapsed < cfg.search_ignore_s:
            return DriveCommand(cfg.search_steer, cfg.search_speed,
                                "parking_logic_search_ignore")
        dist = self._sector_min_mm(scan, cfg.search_sector_ros_deg)
        if dist <= cfg.search_detect_mm:
            if self._detect_since is None:
                self._detect_since = now_s
            if now_s - self._detect_since >= cfg.detect_hold_s:
                self._track_lateral(dist)
                self._enter(ParkingLogicState.FORWARD_AFTER_DETECT, now_s)
                return DriveCommand(cfg.search_steer, cfg.forward_after_detect_speed,
                                    "parking_logic_forward_after_detect")
        else:
            self._detect_since = None
        return DriveCommand(cfg.search_steer, cfg.search_speed, "parking_logic_search")

    def _forward_after_detect(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        cfg = self.config
        self._track_lateral(self._sector_min_mm(scan, cfg.search_sector_ros_deg))
        if elapsed >= cfg.forward_after_detect_s:
            self._plan_straight_back()
            self._enter(ParkingLogicState.STOP_PAUSE, now_s)
            return DriveCommand(cfg.arc_steer, 0, "parking_logic_stop_pause")
        return DriveCommand(cfg.search_steer, cfg.forward_after_detect_speed,
                            "parking_logic_forward_after_detect")

    def _stop_pause(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        # Stand still and pre-turn the wheels to the arc steer, so the arc starts
        # at full lock instead of spending its first part turning the rack.
        cfg = self.config
        if elapsed >= cfg.stop_pause_s:
            self._enter(ParkingLogicState.ARC_BACK, now_s)
            return DriveCommand(cfg.arc_steer, cfg.arc_speed, "parking_logic_arc_back")
        return DriveCommand(cfg.arc_steer, 0, "parking_logic_stop_pause")

    def _arc_back(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        cfg = self.config
        if elapsed >= cfg.arc_back_s:
            self._enter(ParkingLogicState.STRAIGHT_BACK, now_s)
            return DriveCommand(cfg.straight_steer, cfg.straight_back_speed,
                                "parking_logic_straight_back")
        return DriveCommand(cfg.arc_steer, cfg.arc_speed, "parking_logic_arc_back")

    def _straight_back(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        cfg = self.config
        if elapsed >= self.straight_back_plan_s:
            self._enter(ParkingLogicState.PARK_HOLD, now_s)
            return DriveCommand(0, 0, "parking_logic_park_hold")
        return DriveCommand(cfg.straight_steer, cfg.straight_back_speed,
                            "parking_logic_straight_back")

    # --- after parking -----------------------------------------------------
    def _park_hold(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        # Parked: speed 0, steer 0.  Timed by elapsed time, never a blocking sleep,
        # so the caller's sensor/serial loop keeps running every frame.
        cfg = self.config
        if elapsed >= cfg.park_hold_s:
            if cfg.exit_approach_s > 0.0:
                self._enter(ParkingLogicState.EXIT_APPROACH, now_s)
                return DriveCommand(cfg.exit_straight_steer, cfg.exit_speed,
                                    "parking_logic_exit_approach")
            self._enter(ParkingLogicState.EXIT_RIGHT, now_s)
            return DriveCommand(cfg.exit_right_steer, cfg.exit_speed,
                                "parking_logic_exit_right")
        return DriveCommand(0, 0, "parking_logic_park_hold")

    def _exit_approach(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        # Straight forward out of the bay so the right turn starts deeper in the aisle.
        cfg = self.config
        if elapsed >= cfg.exit_approach_s:
            self._enter(ParkingLogicState.EXIT_RIGHT, now_s)
            return DriveCommand(cfg.exit_right_steer, cfg.exit_speed,
                                "parking_logic_exit_right")
        return DriveCommand(cfg.exit_straight_steer, cfg.exit_speed, "parking_logic_exit_approach")

    def _exit_right(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        # Right steer, forward: leave the bay and turn the body toward the exit.
        cfg = self.config
        if elapsed >= cfg.exit_right_s:
            if cfg.exit_straight_s <= 0.0:
                self._enter(ParkingLogicState.EXIT_DONE, now_s)
                return DriveCommand(cfg.exit_straight_steer, cfg.exit_speed,
                                    "parking_logic_exit_done")
            self._enter(ParkingLogicState.EXIT_STRAIGHT, now_s)
            return DriveCommand(cfg.exit_straight_steer, cfg.exit_speed,
                                "parking_logic_exit_straight")
        return DriveCommand(cfg.exit_right_steer, cfg.exit_speed, "parking_logic_exit_right")

    def _exit_straight(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        cfg = self.config
        if elapsed >= cfg.exit_straight_s:
            self._enter(ParkingLogicState.EXIT_DONE, now_s)
            return DriveCommand(cfg.exit_straight_steer, cfg.exit_speed, "parking_logic_exit_done")
        return DriveCommand(cfg.exit_straight_steer, cfg.exit_speed, "parking_logic_exit_straight")

    def _exit_done(self, scan, now_s: float, elapsed: float) -> DriveCommand:
        # The main loop switches to normal driving as soon as it sees exit_done.
        # Should it keep stepping (hand-off unavailable), keep rolling straight.
        cfg = self.config
        return DriveCommand(cfg.exit_straight_steer, cfg.exit_speed, "parking_logic_exit_done")
