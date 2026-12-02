"""좌/우 선 1개씩 가이드: 합성 원근 영상으로 선 선택, 중앙 오차 부호, 유지/lost 확인."""
import cv2
import numpy as np

from ctrl_zero.vision.lane_pair_guide import LanePairGuide, LanePairGuideConfig

W, H = 640, 480


def C(**kw):
    """합성 영상의 소실점 높이(200 px)에 맞춘 설정. 기본은 정중앙(center) 모드."""
    base = dict(lateral_mode="center", horizon_y_ratio=200 / H)
    base.update(kw)
    return LanePairGuideConfig(**base)


def _frame(shift_px=0, vp_dx=0, distractor=False):
    img = np.full((H, W, 3), 130, np.uint8)
    vp = (W // 2 + vp_dx, 200)
    for x_bottom in (40 + shift_px, 600 + shift_px):          # 차선 두 줄 (원근: 소실점으로 모임)
        cv2.line(img, (x_bottom, H - 1), vp, (235, 235, 235), 4)
    cv2.rectangle(img, (0, 0), (W, 240), (130, 130, 130), -1)  # 소실점 근처는 지움
    if distractor:  # 오른쪽 바깥 주차된 흰 차 + 가로 주차선
        cv2.rectangle(img, (560, 250), (640, 330), (250, 250, 250), -1)
        cv2.line(img, (500, 300), (640, 300), (235, 235, 235), 4)
    return img


def test_centered_both_lines():
    r = LanePairGuide(C()).update(_frame(), now_s=0.0)
    assert r.state == "both"
    assert abs(r.lateral) < 0.03 and abs(r.heading) < 0.03 and abs(r.steer) <= 3


def test_car_left_of_center_steers_right():
    r = LanePairGuide(C()).update(_frame(shift_px=60), now_s=0.0)   # 차선이 오른쪽으로 밀림
    assert r.lateral > 0.1 and r.steer > 0


def test_heading_sign():
    r = LanePairGuide(C(k_lateral=0.0)).update(_frame(vp_dx=60), now_s=0.0)
    assert r.heading > 0.1 and r.steer > 0


def test_distractors_ignored():
    r = LanePairGuide(C()).update(_frame(distractor=True), now_s=0.0)
    assert r.state == "both" and abs(r.lateral) < 0.05


def test_one_side_then_lost():
    g = LanePairGuide(C(hold_s=0.3, lost_timeout_s=1.0))
    g.update(_frame(), now_s=0.0)                     # 폭 기억
    only_left = _frame()
    only_left[:, W // 2:] = 130
    r = g.update(only_left, now_s=0.5)
    assert r.state == "left_only" and abs(r.lateral) < 0.05
    blank = np.full((H, W, 3), 130, np.uint8)
    assert g.update(blank, now_s=0.9).state == "holding_none"
    assert g.update(blank, now_s=2.0).state == "lost"


def test_hold_left_keeps_start_offset():
    g = LanePairGuide(C(lateral_mode="hold_left"))
    g.update(_frame(shift_px=60), now_s=0.0, capture_hold=True)   # 출발 위치 (중앙 아님)
    same = g.update(_frame(shift_px=60), now_s=0.1)
    assert abs(same.lateral) < 0.02                                # 출발 위치 그대로면 오차 0
    drifted = g.update(_frame(shift_px=100), now_s=1.0)           # 차가 왼쪽으로 밀림 -> 선이 오른쪽으로
    assert drifted.lateral > 0.05 and drifted.steer > 0


def test_left_only_without_width_is_heading_only():
    g = LanePairGuide(C())
    only_left = _frame(vp_dx=60)
    only_left[:, W // 2:] = 130
    r = g.update(only_left, now_s=0.0)
    assert r.state == "left_only" and r.lateral is None and r.heading > 0.1 and r.steer > 0
