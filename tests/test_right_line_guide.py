"""오른쪽 주차선 1개 가이드: BEV 에서 그린 장면을 원근 영상으로 바꿔 넣고 오차/조향 부호를 확인."""
import math

import cv2
import numpy as np

from ctrl_zero.vision.right_line_guide import RightLineGuide, RightLineGuideConfig

W, H = 640, 480


def _scene(cfg: RightLineGuideConfig, right_line_x_m: float, heading_deg: float = 0.0, extra_far_x_m=None):
    """차 중심 기준 오른쪽 right_line_x_m 에 선이 있는 바닥을 BEV 로 그리고 카메라 영상으로 투영."""
    g = RightLineGuide(cfg)
    g._ensure_homography(W, H)
    ppm = g._px_per_m()
    car_x = g._car_x(W, H)
    bev = np.full((cfg.bev_height_px, cfg.bev_width_px, 3), 90, np.uint8)
    slope = -math.tan(math.radians(heading_deg))  # x = slope*y + b, + heading = 앞쪽이 오른쪽으로
    for xm in [right_line_x_m] + ([extra_far_x_m] if extra_far_x_m is not None else []):
        yb = cfg.bev_height_px - 1
        xb = car_x + xm * ppm
        b = xb - slope * yb
        cv2.line(bev, (int(b), 0), (int(slope * yb + b), yb), (255, 255, 255), 6)
    img = cv2.warpPerspective(bev, g._Hinv, (W, H))
    return img


def _cfg(**kw):
    base = dict(bev_ground_width_m=2.0, slot_width_m=0.95, ema_alpha=1.0, hough_threshold=40)
    base.update(kw)
    return RightLineGuideConfig(**base)


def test_centered_car_gives_zero_error():
    cfg = _cfg()
    img = _scene(cfg, right_line_x_m=0.475)  # 선이 정확히 폭/2 오른쪽 -> 중앙에 있음
    res = RightLineGuide(cfg).update(img, now_s=0.0)
    assert res.state == "tracking"
    assert abs(res.lateral_m) < 0.03
    assert abs(res.heading_deg) < 2.0
    assert abs(res.steer) <= 5


def test_car_left_of_center_steers_right():
    cfg = _cfg()
    img = _scene(cfg, right_line_x_m=0.70)   # 중앙선이 차보다 0.225 m 오른쪽
    res = RightLineGuide(cfg).update(img, now_s=0.0)
    assert abs(res.lateral_m - 0.225) < 0.03
    assert res.steer > 0


def test_heading_error_sign():
    cfg = _cfg(k_lateral=0.0)
    img = _scene(cfg, right_line_x_m=0.475, heading_deg=8.0)
    res = RightLineGuide(cfg).update(img, now_s=0.0)
    assert 5.0 < res.heading_deg < 11.0
    assert res.steer > 0


def test_picks_closest_line_when_two_visible():
    cfg = _cfg(roi_left_ratio=0.3)
    img = _scene(cfg, right_line_x_m=0.475, extra_far_x_m=0.90)
    res = RightLineGuide(cfg).update(img, now_s=0.0)
    assert abs(res.lateral_m) < 0.03


def test_hold_then_lost():
    cfg = _cfg(lost_timeout_s=1.0)
    g = RightLineGuide(cfg)
    assert g.update(_scene(cfg, 0.475), now_s=0.0).state == "tracking"
    blank = np.full((H, W, 3), 90, np.uint8)
    held = g.update(blank, now_s=0.5)
    assert held.state == "holding" and held.steer is not None
    lost = g.update(blank, now_s=1.6)
    assert lost.state == "lost" and lost.steer is None


def test_ema_smooths_jump():
    cfg = _cfg(ema_alpha=0.3)
    g = RightLineGuide(cfg)
    g.update(_scene(cfg, 0.475), now_s=0.0)
    jumped = g.update(_scene(cfg, 0.775), now_s=0.03)  # 실제로는 0.3 m 이동
    assert 0.05 < jumped.lateral_m < 0.2
