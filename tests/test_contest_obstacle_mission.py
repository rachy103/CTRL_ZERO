from __future__ import annotations

from ctrl_zero.control import DriveCommand
from ctrl_zero.obstacles import (
    ContestObstacleMission,
    ContestObstacleMissionConfig,
    ContestObstaclePhase,
    detect_contest_car,
)
from ctrl_zero.perception import BoundingBox, DetectedObject
from ctrl_zero.safety import SafetyDecision
from ctrl_zero.vision.base import LaneReference
from main import apply_obstacle_mission_override


FRAME_WIDTH = 640
FRAME_HEIGHT = 480


def car_with_area(area: float, center_x: float = 320.0) -> DetectedObject:
    width = 50.0
    height = area / width
    return DetectedObject(
        class_name="car",
        confidence=0.90,
        bbox=BoundingBox(center_x - width / 2.0, 20.0, center_x + width / 2.0, 20.0 + height),
    )


def near_car(center_x: float = 320.0, bottom_y: float = 400.0) -> DetectedObject:
    return DetectedObject(
        class_name="car",
        confidence=0.90,
        bbox=BoundingBox(center_x - 40.0, bottom_y - 80.0, center_x + 40.0, bottom_y),
    )


def lane_refs(lane1_x: float, lane2_x: float) -> dict[str, LaneReference]:
    return {
        "lane1": LaneReference(name="lane1", near_x=lane1_x, far_x=lane1_x, near_y=456, far_y=326, width_px=200.0),
        "lane2": LaneReference(name="lane2", near_x=lane2_x, far_x=lane2_x, near_y=456, far_y=326, width_px=200.0),
    }


def config(**overrides) -> ContestObstacleMissionConfig:
    values = {"trigger_frames": 1, "camera_trigger_far_y_ratio": 0.4, "retrigger_cooldown_s": 1.0}
    values.update(overrides)
    return ContestObstacleMissionConfig(**values)


def step(mission, *, now_s, objects=(), lane=2, hold=False, refs=None, cruise_speed=None):
    return mission.step(
        objects=objects,
        current_lane=f"lane{lane}" if lane is not None else None,
        frame_width=FRAME_WIDTH,
        frame_height=FRAME_HEIGHT,
        cruise_speed=cruise_speed,
        now_s=now_s,
        hold=hold,
        lane_references=refs,
    )


def pass_one(mission, start_s: float, lane: int) -> float:
    """Avoid the car in `lane` and finish on the centred target lane; return the end time."""
    assert step(mission, now_s=start_s, objects=[near_car()], lane=lane) is not None
    target_centred = lane_refs(320.0, 800.0) if lane == 2 else lane_refs(-160.0, 320.0)
    t = start_s
    while mission.active:
        t += 0.1
        step(mission, now_s=t, lane=lane, refs=target_centred)
    return t


def test_car_detection_uses_center_region_and_bbox_area():
    centered = car_with_area(6000.0)
    observation = detect_contest_car([centered], FRAME_WIDTH)
    assert observation.detected
    assert observation.area == 6000.0

    outside_first = car_with_area(6000.0, center_x=100.0)
    observation = detect_contest_car([outside_first, centered], FRAME_WIDTH)
    assert observation.obj is centered


def test_car_detection_picks_the_largest_central_car():
    far_first = car_with_area(3000.0, center_x=300.0)
    near = car_with_area(9000.0, center_x=340.0)
    bigger_but_outside = car_with_area(20000.0, center_x=600.0)
    observation = detect_contest_car([far_first, near, bigger_but_outside], FRAME_WIDTH)
    assert observation.obj is near
    assert observation.area == 9000.0


def test_trigger_needs_consecutive_near_car_frames():
    mission = ContestObstacleMission(config(trigger_frames=3))
    base = DriveCommand(steer=13, speed=255, reason="contest")

    assert step(mission, now_s=0.0, objects=[near_car()]) is None
    assert step(mission, now_s=0.1, objects=[near_car()]) is None
    assert step(mission, now_s=0.2, objects=[]) is None
    assert mission.trigger_counter == 0
    for t in (0.3, 0.4):
        command = step(mission, now_s=t, objects=[near_car()])
        assert apply_obstacle_mission_override(base, command, SafetyDecision.clear()) is base

    command = step(mission, now_s=0.5, objects=[near_car()], cruise_speed=200)
    assert command == DriveCommand(-60, 200, "obstacle_avoid_shift_out")
    assert mission.phase == ContestObstaclePhase.AVOID_SHIFT_OUT


def test_far_car_does_not_trigger_but_zero_ratio_triggers_any_central_car():
    far = near_car(bottom_y=150.0)          # 150 / 480 = 0.31 < 0.4
    mission = ContestObstacleMission(config())
    assert step(mission, now_s=0.0, objects=[far]) is None
    assert mission.present_reason().startswith("car_too_far")

    mission = ContestObstacleMission(config(camera_trigger_far_y_ratio=0.0))
    assert step(mission, now_s=0.0, objects=[far]) is not None


def test_lane1_shifts_right_lane2_shifts_left():
    mission = ContestObstacleMission(config())
    assert step(mission, now_s=0.0, objects=[near_car()], lane=1).steer == 60
    mission = ContestObstacleMission(config())
    assert step(mission, now_s=0.0, objects=[near_car()], lane=2).steer == -60


def test_car_in_the_other_lane_is_ignored():
    mission = ContestObstacleMission(config())
    refs = lane_refs(160.0, 480.0)
    # We are in lane2, the car sits on lane1's centreline.
    assert step(mission, now_s=0.0, objects=[near_car(center_x=200.0)], lane=2, refs=refs) is None
    assert mission.present_reason() == "car_in_other_lane(car=lane1)"
    assert step(mission, now_s=0.1, objects=[near_car(center_x=440.0)], lane=2, refs=refs) is not None


def test_avoidance_ends_when_target_lane_is_centred_and_locks_it():
    mission = ContestObstacleMission(config())
    step(mission, now_s=0.0, objects=[near_car()], lane=2)

    # Target lane1 still off to the left: keep steering.
    assert step(mission, now_s=0.4, lane=2, refs=lane_refs(100.0, 500.0)) == DriveCommand(-60, 255, "obstacle_avoid_auto")
    # Centred for auto_settle_frames (2) frames: release, lock lane1, cooldown.
    assert step(mission, now_s=0.5, lane=2, refs=lane_refs(320.0, 800.0)) is not None
    assert step(mission, now_s=0.6, lane=2, refs=lane_refs(320.0, 800.0)) is None
    assert mission.phase == ContestObstaclePhase.LANE_FOLLOW
    assert mission.locked_lane_label(now_s=0.7) == "lane1"
    assert mission.current_lane == 1
    assert step(mission, now_s=0.7, objects=[near_car()], lane=2) is None      # cooldown


def test_max_shift_time_just_finishes():
    mission = ContestObstacleMission(config(auto_max_shift_s=2.5))
    step(mission, now_s=0.0, objects=[near_car()], lane=2)
    assert step(mission, now_s=2.4, objects=[near_car()], lane=2) is not None
    # Time is up with the car still in view: no re-chain, back to lane following.
    assert step(mission, now_s=2.5, objects=[near_car()], lane=2) is None
    assert mission.phase == ContestObstaclePhase.LANE_FOLLOW
    assert mission.avoid_count == 1


def test_only_three_avoidances():
    mission = ContestObstacleMission(config(retrigger_cooldown_s=0.0))
    t = pass_one(mission, 0.0, lane=2)
    t = pass_one(mission, t + 2.0, lane=1)
    t = pass_one(mission, t + 2.0, lane=2)
    assert mission.avoid_count == 3

    # A 4th "car in our lane" (e.g. the last one misread) is ignored.
    for k in range(5):
        assert step(mission, now_s=t + 2.0 + 0.1 * k, objects=[near_car()], lane=1) is None
    assert mission.phase == ContestObstaclePhase.LANE_FOLLOW


def test_obstacle_alert_reflects_sensing_and_active_maneuver():
    mission = ContestObstacleMission(config(trigger_frames=3))
    step(mission, now_s=0.0, objects=[near_car()])
    assert mission.obstacle_alert
    step(mission, now_s=0.1, objects=[])
    assert not mission.obstacle_alert


def test_traffic_light_stop_is_preserved_during_avoidance_override():
    base_command = DriveCommand(12, 0, "traffic_light_stop")
    mission_command = DriveCommand(-60, 255, "obstacle_avoid_shift_out")
    traffic_stop = SafetyDecision(speed_scale=0.0, should_stop=True, reason="traffic_light_stop")
    assert apply_obstacle_mission_override(base_command, mission_command, traffic_stop) is base_command


def test_red_light_hold_freezes_mission_and_green_avoids_immediately():
    mission = ContestObstacleMission(config(trigger_frames=3, retrigger_cooldown_s=5.0))
    mission.cooldown_until_s = 100.0
    for t in (0.0, 0.1, 0.2, 0.3):
        assert step(mission, now_s=t, objects=[near_car()], hold=True) is None
        assert mission.phase == ContestObstaclePhase.LANE_FOLLOW

    # Green: first frame avoids at once (no cooldown, no trigger_frames wait).
    assert step(mission, now_s=0.4, objects=[near_car()]) == DriveCommand(-60, 255, "obstacle_avoid_shift_out")


def test_red_light_hold_cancels_avoidance_and_does_not_count_it():
    mission = ContestObstacleMission(config(retrigger_cooldown_s=5.0))
    step(mission, now_s=0.0, objects=[near_car()], lane=2)
    assert mission.avoid_count == 1

    step(mission, now_s=0.1, objects=[near_car()], lane=2, hold=True)
    assert mission.phase == ContestObstaclePhase.LANE_FOLLOW
    assert mission.avoid_count == 0
    assert mission.cooldown_until_s == 0.0

    assert step(mission, now_s=0.2, objects=[near_car()], lane=2) is not None
    assert mission.avoid_count == 1


def test_layout_121_skips_first_car_then_ignores_lane_check():
    mission = ContestObstacleMission(config(retrigger_cooldown_s=0.0))
    refs = lane_refs(160.0, 480.0)
    # Start in lane2, car 1 sits in lane1: pass it without avoiding.
    for k in range(5):
        assert step(mission, now_s=0.1 * k, objects=[near_car(center_x=200.0)], lane=2, refs=refs) is None
    # Car 2 in lane2: first avoidance, lane2 -> lane1.
    t = pass_one(mission, 1.0, lane=2)
    assert mission.avoid_count == 1 and mission.current_lane == 1
    # Car 3 in lane1, but on a curve it looks closer to lane2's centreline:
    # after the first avoidance the lane check is skipped, so it is still avoided.
    command = step(mission, now_s=t + 2.0, objects=[near_car(center_x=440.0)], lane=1, refs=refs)
    assert command == DriveCommand(60, 255, "obstacle_avoid_shift_out")
    assert mission.avoid_count == 2
