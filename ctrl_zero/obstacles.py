"""Contest obstacle avoidance, camera only.

Three parked cars sit on the course in lanes 1-2-1 or 2-1-2, and we always
start in lane 2.  When a car is in our lane and close (its bbox bottom low in the frame) for ``trigger_frames`` frames
in a row, steer hard toward the other lane until that lane's look-ahead point
is centred, then lock lane following onto it for ``auto_lane_lock_s``.  After
``max_avoids`` avoidances the mission does nothing more.

The lane check (is the car in OUR lane?) only matters before the first
avoidance: in the 1-2-1 layout the first car is in lane 1 and must be passed
without avoiding.  After any avoidance the next car is always in the lane we
just moved into, so from then on every close central car is an obstacle (the
lane check misjudges far cars on curves).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from enum import Enum
from typing import Mapping, Sequence

from ctrl_zero.control import DriveCommand
from ctrl_zero.perception import DetectedObject
from ctrl_zero.vision.base import LaneDetection, LaneReference


class ContestObstaclePhase(str, Enum):
    LANE_FOLLOW = "lane_follow"
    AVOID_SHIFT_OUT = "avoid_shift_out"


@dataclass(frozen=True)
class ContestObstacleMissionConfig:
    enabled: bool = True
    camera_min_confidence: float = 0.50
    # Trigger once bbox bottom / frame height >= this (a closer car sits lower).
    # 0.0 = any central car triggers.
    camera_trigger_far_y_ratio: float = 0.55
    trigger_frames: int = 5
    cruise_speed: int = 255
    lane2_shift_steer: int = -60
    lane1_shift_steer: int = 60
    retrigger_cooldown_s: float = 1.0
    # The shift-out ends when the target lane's look-ahead point
    #   (near_y + auto_lookahead_ratio * (far_y - near_y), 0 = near, 1 = far)
    # is within auto_center_tolerance_norm of the frame centre for
    # auto_settle_frames in a row, never before auto_min_shift_s and always by
    # auto_max_shift_s.
    auto_lookahead_ratio: float = 0.40
    auto_center_tolerance_norm: float = 0.12
    auto_settle_frames: int = 2
    auto_min_shift_s: float = 0.30
    auto_max_shift_s: float = 2.50
    auto_lane_lock_s: float = 1.50
    max_avoids: int = 3


@dataclass(frozen=True)
class ContestCarObservation:
    detected: bool
    area: float
    obj: DetectedObject | None = None


def detect_contest_car(
    objects: Sequence[DetectedObject],
    frame_width: int,
    min_confidence: float = 0.50,
) -> ContestCarObservation:
    """Find the nearest car in the central 50% (largest bbox) and report its bbox area."""
    x_min = int(float(frame_width) * 0.25)
    x_max = int(float(frame_width) * 0.75)
    best: ContestCarObservation | None = None
    for obj in objects:
        if obj.class_name != "car" or obj.confidence < min_confidence:
            continue
        center_x = int(obj.bbox.center_x)
        if x_min <= center_x <= x_max:
            area = float(int(obj.bbox.width) * int(obj.bbox.height))
            # Several cars in view: the biggest bbox is the closest one.
            if best is None or area > best.area:
                best = ContestCarObservation(True, area, obj)
    return best if best is not None else ContestCarObservation(False, 0.0, None)


class ContestObstacleMission:
    def __init__(self, config: ContestObstacleMissionConfig | None = None):
        self.config = config or ContestObstacleMissionConfig()
        self.phase = ContestObstaclePhase.LANE_FOLLOW
        self.current_lane: int | None = None
        self.avoidance_source_lane: int | None = None
        self.active_shift_steer = 0
        self.avoid_count = 0
        self.latest_frame_width: int | None = None
        self.latest_frame_height: int | None = None
        self.latest_lane_references: Mapping[str, LaneReference] = {}
        self.last_car = ContestCarObservation(False, 0.0, None)
        self.trigger_counter = 0
        self.phase_started_s = 0.0
        self.cooldown_until_s = 0.0
        self.cruise_speed = int(self.config.cruise_speed)
        self._resume_pending = False
        self.auto_settle_counter = 0
        self.auto_target_error: float | None = None
        self.locked_lane: int | None = None
        self.lane_lock_until_s = 0.0

    @property
    def active(self) -> bool:
        return self.phase != ContestObstaclePhase.LANE_FOLLOW

    @property
    def obstacle_alert(self) -> bool:
        return self.active or self._obstacle_present()

    def locked_lane_label(self, now_s: float | None = None) -> str | None:
        """Lane the follower must track right after an avoidance."""
        now = time.monotonic() if now_s is None else float(now_s)
        if self.locked_lane is None or now >= self.lane_lock_until_s:
            return None
        return f"lane{self.locked_lane}"

    def avoidance_target_lane(self) -> int | None:
        return {1: 2, 2: 1}.get(self.avoidance_source_lane)

    def car_lane(self) -> int | None:
        """Lane (1/2) whose centreline is closest to the car's bbox bottom-centre."""
        obj = self.last_car.obj
        if obj is None:
            return None
        x = float(obj.bbox.center_x)
        y = float(obj.bbox.bottom_y)
        best: tuple[float, int] | None = None
        for number in (1, 2):
            ref = self.latest_lane_references.get(f"lane{number}")
            if ref is None:
                continue
            dist = abs(_reference_x_at_y(ref.near_x, ref.far_x, ref.near_y, ref.far_y, y) - x)
            if best is None or dist < best[0]:
                best = (dist, number)
        return None if best is None else best[1]

    def present_reason(self) -> str:
        """Why _obstacle_present() is / is not True (first failing gate)."""
        if self.current_lane not in (1, 2):
            return f"no_lane(current_lane={self.current_lane})"
        if not self.last_car.detected:
            return "no_camera_car"
        car_lane = self.car_lane() if self.avoid_count == 0 else None
        if car_lane is not None and car_lane != self.current_lane:
            return f"car_in_other_lane(car=lane{car_lane})"
        if not self._camera_is_near():
            return f"car_too_far(far_y={self._car_far_y_ratio():.3f}<{self.config.camera_trigger_far_y_ratio:.3f})"
        return "present"

    def debug_status(self) -> dict[str, object]:
        car = self.last_car
        return {
            "phase": self.phase.value,
            "active": self.active,
            "current_lane": self.current_lane,
            "camera_car": car.detected,
            "car_far_y_ratio": self._car_far_y_ratio(),
            "camera_trigger_far_y_ratio": self.config.camera_trigger_far_y_ratio,
            "car_conf": None if car.obj is None else float(car.obj.confidence),
            "trigger_counter": self.trigger_counter,
            "trigger_frames": self.config.trigger_frames,
            "present": self._obstacle_present(),
            "alert": self.obstacle_alert,
            "reason": self.present_reason(),
            "source_lane": self.avoidance_source_lane,
            "shift_steer": self.active_shift_steer,
            "auto_err": self.auto_target_error,
            "auto_settle": self.auto_settle_counter,
            "locked_lane": self.locked_lane_label(),
            "avoid_count": self.avoid_count,
            "max_avoids": self.config.max_avoids,
        }

    def step(
        self,
        *,
        objects: Sequence[DetectedObject],
        current_lane: int | str | None,
        frame_width: int,
        frame_height: int | None = None,
        cruise_speed: int | None = None,
        now_s: float | None = None,
        hold: bool = False,
        lane_references: Mapping[str, LaneReference] | None = None,
    ) -> DriveCommand | None:
        now = time.monotonic() if now_s is None else float(now_s)
        self.latest_lane_references = dict(lane_references or {})
        self.latest_frame_width = int(frame_width) if frame_width else None
        self.latest_frame_height = int(frame_height) if frame_height else None
        observed_lane = _contest_lane_number(current_lane)
        if self.locked_lane is not None and now < self.lane_lock_until_s:
            # Right after an avoidance trust the lane we drove into, not the label.
            observed_lane = self.locked_lane
        if self.active:
            # Mid-change the label flips around; we are heading into the target lane.
            observed_lane = self.avoidance_target_lane()
        if observed_lane is not None:
            self.current_lane = observed_lane
        self.last_car = detect_contest_car(objects, frame_width, self.config.camera_min_confidence)
        if cruise_speed is not None:
            self.cruise_speed = int(cruise_speed)

        if not self.config.enabled:
            return None
        if hold:
            # Stopped at a red light: freeze, so no timer runs out while stopped.
            self._hold()
            return None
        if self.active:
            return self._shift_out_command(now)
        if self.avoid_count >= self.config.max_avoids:
            # Every car has been passed: no more avoidance.
            self.trigger_counter = 0
            return None
        if self._resume_pending:
            # First frame after green: avoid right away if a car is ahead.
            self._resume_pending = False
            if self._obstacle_present():
                return self._begin_shift_out(now)
        if now < self.cooldown_until_s:
            self.trigger_counter = 0
            return None
        self.trigger_counter = self.trigger_counter + 1 if self._obstacle_present() else 0
        if self.trigger_counter < max(1, self.config.trigger_frames):
            return None
        return self._begin_shift_out(now)

    def _hold(self) -> None:
        if self.active:
            self.avoid_count -= 1       # cut short at the light: that car was not passed
        self.phase = ContestObstaclePhase.LANE_FOLLOW
        self.trigger_counter = 0
        self.avoidance_source_lane = None
        self.active_shift_steer = 0
        self.cooldown_until_s = 0.0
        self.auto_settle_counter = 0
        self.auto_target_error = None
        self.locked_lane = None
        self.lane_lock_until_s = 0.0
        self._resume_pending = True

    def _obstacle_present(self) -> bool:
        """A close central car in our lane (no consecutive-frame count)."""
        if self.current_lane not in (1, 2) or not self.last_car.detected:
            return False
        # Lane check only before the first avoidance (see module docstring).
        car_lane = self.car_lane() if self.avoid_count == 0 else None
        if car_lane is not None and car_lane != self.current_lane:
            return False
        return self._camera_is_near()

    def _camera_is_near(self) -> bool:
        threshold = self.config.camera_trigger_far_y_ratio
        if threshold <= 0.0 or not self.latest_frame_height:
            return True
        return self._car_far_y_ratio() >= threshold

    def _car_far_y_ratio(self) -> float:
        if self.last_car.obj is None or not self.latest_frame_height:
            return 0.0
        return self.last_car.obj.bbox.bottom_y / float(self.latest_frame_height)

    def _begin_shift_out(self, now_s: float) -> DriveCommand:
        self.avoid_count += 1
        self.trigger_counter = 0
        self.phase = ContestObstaclePhase.AVOID_SHIFT_OUT
        self.phase_started_s = now_s
        self.auto_settle_counter = 0
        self.auto_target_error = None
        self.locked_lane = None
        self.lane_lock_until_s = 0.0
        self.avoidance_source_lane = self.current_lane
        self.active_shift_steer = (
            self.config.lane2_shift_steer if self.current_lane == 2 else self.config.lane1_shift_steer
        )
        print(f"[OBSTACLE] avoid {self.avoid_count}/{self.config.max_avoids} "
              f"lane{self.current_lane} -> lane{self.avoidance_target_lane()} "
              f"steer={self.active_shift_steer:+d}", flush=True)
        return self._command(self.active_shift_steer, "obstacle_avoid_shift_out")

    def _target_lookahead_error(self) -> float | None:
        """Normalised x error of the target lane's look-ahead point vs frame centre."""
        target = self.avoidance_target_lane()
        width = self.latest_frame_width
        ref = self.latest_lane_references.get(f"lane{target}") if target is not None else None
        if ref is None or not width:
            return None
        ratio = min(max(float(self.config.auto_lookahead_ratio), 0.0), 1.0)
        y = ref.near_y + ratio * (ref.far_y - ref.near_y)
        x = _reference_x_at_y(ref.near_x, ref.far_x, ref.near_y, ref.far_y, y)
        center = width / 2.0
        return (x - center) / max(center, 1.0)

    def _shift_out_command(self, now_s: float) -> DriveCommand | None:
        # Hold the shift steer until the target lane is centred, then hand over
        # to the lane follower locked onto that lane.  Frames where the target
        # lane is not visible are not judged (steer is held).
        elapsed = now_s - self.phase_started_s
        if elapsed >= max(0.0, self.config.auto_max_shift_s):
            self._finish_avoidance(now_s)
            return None
        error = self._target_lookahead_error()
        self.auto_target_error = error
        if error is not None and abs(error) <= self.config.auto_center_tolerance_norm:
            self.auto_settle_counter += 1
        else:
            self.auto_settle_counter = 0
        if (
            elapsed >= max(0.0, self.config.auto_min_shift_s)
            and self.auto_settle_counter >= max(1, self.config.auto_settle_frames)
        ):
            target = self.avoidance_target_lane()
            self._finish_avoidance(now_s)
            self.current_lane = target
            self.locked_lane = target
            self.lane_lock_until_s = now_s + max(0.0, self.config.auto_lane_lock_s)
            return None
        return self._command(self.active_shift_steer, "obstacle_avoid_auto")

    def _finish_avoidance(self, now_s: float) -> None:
        self.phase = ContestObstaclePhase.LANE_FOLLOW
        self.trigger_counter = 0
        self.avoidance_source_lane = None
        self.active_shift_steer = 0
        self.cooldown_until_s = now_s + max(0.0, self.config.retrigger_cooldown_s)

    def _command(self, steering: int, reason: str) -> DriveCommand:
        # Avoidance steering bypasses the lane-follow MAX_STEER limit on purpose;
        # only the Arduino protocol cap (+/-100) applies downstream.
        return DriveCommand(steer=int(steering), speed=self.cruise_speed, reason=reason)


def _contest_lane_number(value: int | str | None) -> int | None:
    if isinstance(value, int):
        return value if value in (1, 2) else None
    normalized = str(value or "").lower().strip()
    if normalized in {"1", "lane1"}:
        return 1
    if normalized in {"2", "lane2"}:
        return 2
    # Composite labels ("lane2 target=lane1", "mode=lane_area target=lane2 ..."):
    # prefer an explicit target=laneN token, then a bare laneN token.
    tokens = normalized.split()
    for token in tokens:
        if token.startswith("target="):
            parsed = _contest_lane_number(token.split("=", 1)[1])
            if parsed is not None:
                return parsed
    for token in tokens:
        if token == "lane1":
            return 1
        if token == "lane2":
            return 2
    return None


def _reference_x_at_y(near_x: float, far_x: float | None, near_y: int, far_y: int, y: float) -> float:
    if far_x is None:
        return near_x
    span = max(float(near_y - far_y), 1.0)
    ratio = min(max((y - far_y) / span, 0.0), 1.0)
    return far_x + ratio * (near_x - far_x)


def _current_lane_label(lane: LaneDetection) -> str:
    if lane.lane_label:
        return lane.lane_label
    for token in lane.lane_pair_label.split():
        if token.startswith("target=lane"):
            return token.split("=", 1)[1]
    return ""


def lock_lane_detection(lane: LaneDetection, target_label: str | None) -> LaneDetection:
    """Re-centre a lane detection on target_label's reference (if visible)."""
    if not target_label:
        return lane
    target = lane.lane_references.get(target_label)
    if target is None:
        return lane
    center_near = target.near_x
    center_far = target.far_x
    offset_px = center_near - lane.frame_center_x
    heading_deg = None
    if center_far is not None:
        heading_deg = math.degrees(math.atan2(center_far - center_near, max(target.near_y - target.far_y, 1)))
    return replace(
        lane,
        left_fit=target.fit,
        right_fit=None,
        lane_center_near_x=center_near,
        lane_center_far_x=center_far,
        offset_px=offset_px,
        offset_norm=offset_px / max(lane.frame_center_x, 1.0),
        heading_deg=heading_deg,
        lane_width_px=target.width_px or lane.lane_width_px,
        lane_label=target_label,
        lane_pair_label=f"{lane.lane_pair_label} lane_change={_current_lane_label(lane)}->{target_label}",
    )
