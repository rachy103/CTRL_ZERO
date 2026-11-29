"""출발 마커 4곳에서 전방 차선 가이드(lane_pair)를 폐루프로 확인하는 시뮬레이션.

    python scripts/check_lane_guide_starts.py          # 결과 표
    set KLAT=150 & python scripts/check_lane_guide_starts.py   # 게인 바꿔 보기 (PowerShell: $env:KLAT=150)

Closed-loop check of LanePairGuide from the 4 start markers.

Renders the parking area through a pinhole camera (640x480, HFOV 70.42, h=0.8 m,
pitch tuned so the horizon sits at ~0.33 like the user's screenshots), runs the
guide every frame, moves a bicycle model, and reports lateral drift / heading at
the stop point.  Right aisle line is drawn thin and faint like on the real mat.
"""
import math, sys
import cv2, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root
from ctrl_zero.vision.lane_pair_guide import LanePairGuide, LanePairGuideConfig

W, H = 640, 480
KLAT = float(__import__("os").environ.get("KLAT", "120"))
F = 320 / math.tan(math.radians(70.42 / 2))
PITCH = math.atan((240 - 0.33 * H) / F)
CAM_H, CAM_FWD = 0.8, 0.067
WB, MAXDEG = 0.603, 18.08
V = 0.778 * 150 / 255
DIV = (-0.8727, 0.0685, 1.0095, 1.9541, 2.8975)
MOUTH, TOP, SOUTH, ENTRY = 0.2205, 1.5317, -1.436, 3.8793
MARKERS = {1: (4.121, -0.749), 2: (4.121, -0.461), 3: (4.433, -0.749), 4: (4.433, -0.461)}

def project(pts_w, pose):
    x0, y0, yaw = pose
    cxw, cyw = x0 + CAM_FWD * math.cos(yaw), y0 + CAM_FWD * math.sin(yaw)
    out = []
    for (px, py, pz) in pts_w:
        dx, dy = px - cxw, py - cyw
        Z = dx * math.cos(yaw) + dy * math.sin(yaw)
        X = dx * math.sin(yaw) - dy * math.cos(yaw)
        Y = pz - CAM_H
        zc = Z * math.cos(PITCH) - Y * math.sin(PITCH)
        yc = -(Y * math.cos(PITCH) + Z * math.sin(PITCH))
        if zc < 0.15:
            return None
        out.append((320 + F * X / zc, 240 + F * yc / zc))
    return np.array(out, np.float32)

def ground_strip(img, a, b, width, color, pose, step=0.08):
    a, b = np.array(a, float), np.array(b, float)
    L = np.linalg.norm(b - a); d = (b - a) / L; n = np.array([-d[1], d[0]]) * width / 2
    t = 0.0
    while t < L:
        p, q = a + d * t, a + d * min(t + step, L)
        quad = project([(*(p + n), 0), (*(q + n), 0), (*(q - n), 0), (*(p - n), 0)], pose)
        if quad is not None:
            cv2.fillConvexPoly(img, quad.astype(np.int32), color, lineType=cv2.LINE_AA)
        t += step

def car_box(img, cxw, cyw, pose):
    corners = []
    for sx in (-0.275, 0.275):
        for sy in (-0.495, 0.495):
            for z in (0.0, 0.41):
                corners.append((cxw + sx, cyw + sy, z))
    pr = project(corners, pose)
    if pr is not None:
        cv2.fillConvexPoly(img, cv2.convexHull(pr.astype(np.int32)), (235, 235, 235), lineType=cv2.LINE_AA)

rng = np.random.default_rng(1)
WRINKLES = [((rng.uniform(-1, 6), rng.uniform(-1.4, 0.2)), rng.uniform(0, math.pi), rng.uniform(0.3, 1.0)) for _ in range(40)]

def render(pose, case):
    img = np.full((H, W, 3), 130, np.uint8)
    img[: int(0.43 * H)] = (90, 110, 120)  # walls / hall above the floor end
    for (p, ang, L) in WRINKLES:            # mat wrinkles (slightly bright streaks)
        q = (p[0] + L * math.cos(ang), p[1] + L * math.sin(ang))
        ground_strip(img, p, q, 0.04, (142, 142, 142), pose, step=0.2)
    paint, faint = (235, 235, 235), (165, 165, 165)
    ground_strip(img, (-2.0, SOUTH), (6.5, SOUTH), 0.05, paint, pose)         # left aisle line
    ground_strip(img, (DIV[0], MOUTH), (DIV[-1], MOUTH), 0.03, faint, pose)   # right aisle line (faint)
    for x in DIV:
        ground_strip(img, (x, MOUTH), (x, TOP), 0.05, paint, pose)
    ground_strip(img, (DIV[0], TOP), (DIV[-1], TOP), 0.05, paint, pose)
    ground_strip(img, (ENTRY, SOUTH), (ENTRY, MOUTH), 0.05, paint, pose)       # entry line (horizontal in image)
    for x in (0.5, 1.5, 2.5, 3.5):                                              # bays on the left side
        ground_strip(img, (x, SOUTH), (x, SOUTH - 1.0), 0.05, paint, pose)
    bays = (2, 4) if case == 1 else (1, 3)
    for b in bays:
        car_box(img, (DIV[b - 1] + DIV[b]) / 2, 0.876, pose)
    img[img[:, :, 0] == 130] = np.clip(130 + rng.normal(0, 4, (int((img[:, :, 0] == 130).sum()), 3)), 0, 255).astype(np.uint8)
    return img

def run(marker, case, yaw0_deg=0.0, bias=0, mode="hold_left", save=None):
    mx, my = MARKERS[marker]
    x, y, yaw = mx + WB, my - 0.235, math.pi + math.radians(yaw0_deg)
    y_start = y
    cfg = LanePairGuideConfig(lateral_mode=mode, target_ratio=0.5, k_lateral=KLAT)
    g = LanePairGuide(cfg)
    dt, t = 1 / 15, 0.0
    # standing still at the start: capture the hold reference
    for _ in range(5):
        g.update(render((x, y, yaw), case), now_s=t, draw=False, capture_hold=True); t += dt
    states = {}
    max_dev = 0.0
    while x > 0.2:  # roughly the stop point for both cases
        fr = render((x, y, yaw), case)
        r = g.update(fr, now_s=t, draw=save is not None and abs(x - 3.0) < 0.03)
        if save is not None and r.debug is not None:
            cv2.imwrite(save, r.debug)
        states[r.state] = states.get(r.state, 0) + 1
        steer = (r.steer if r.steer is not None else 0) + bias
        delta = math.radians(max(-100, min(100, steer)) / 100 * MAXDEG)
        yaw -= V / WB * math.tan(delta) * dt
        x += V * math.cos(yaw) * dt
        y += V * math.sin(yaw) * dt
        t += dt
        max_dev = max(max_dev, abs(y - y_start))
    yaw_err = math.degrees((yaw - math.pi + math.pi) % (2 * math.pi) - math.pi)
    return y - y_start, max_dev, yaw_err, states

if __name__ == "__main__":
    import itertools
    print("marker case yaw0 bias | end dy(m) maxdev yawerr(deg) | states")
    for m, c in itertools.product((1, 2, 3, 4), (1, 2)):
        for yaw0, bias in ((0, 0), (2.0, 0), (-2.0, 6), (0, -6)):
            dy, md, ye, st = run(m, c, yaw0, bias, save=None)
            print(f"  {m}   {c}  {yaw0:+.0f}  {bias:+d} | {dy:+.3f} {md:.3f} {ye:+.2f} | {st}")
