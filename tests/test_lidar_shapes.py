"""LiDAR shape extraction + drive-along recorder."""
from __future__ import annotations

import math

import numpy as np

from ctrl_zero.lidar import LidarConfig
from ctrl_zero.lidar_recorder import LidarRunRecorder, RecorderConfig, RecordingLidarReader
from ctrl_zero.lidar_shapes import ShapeConfig, extract_segments, find_faces, scan_to_xy, wedge_min_mm

STEP = 1.55
CFG = ShapeConfig(raw_angle_for_ros_zero_deg=0.0, min_valid_mm=350.0)


def _ray_seg(ang, a, b):
    """Distance along the ray from the origin at ``ang`` to segment a-b, or None."""
    dx, dy = math.cos(ang), math.sin(ang)
    ex, ey = b[0] - a[0], b[1] - a[1]
    den = dx * ey - dy * ex
    if abs(den) < 1e-12:
        return None
    t = (a[0] * ey - a[1] * ex) / den
    u = (a[0] * dy - a[1] * dx) / den
    return t if t > 0 and 0 <= u <= 1 else None


def _scan(walls, noise_mm=0.0, seed=0):
    """Rows [raw_angle, mm] for a LiDAR at the origin (raw zero 0: ros = -raw)."""
    rng = np.random.default_rng(seed)
    rows = []
    raw = 0.0
    while raw < 360.0:
        ros = math.radians((-raw) % 360.0)
        hits = [h for w in walls for h in [_ray_seg(ros, *w)] if h]
        if hits:
            rows.append((raw, min(hits) * 1000.0 + rng.normal(0, noise_mm)))
        raw += STEP
    return np.array(rows)


def _car_face(x_center, lateral, width=0.55, depth=0.99):
    """A parked car on the right: aisle-facing face at y=-lateral plus its two sides."""
    x0, x1 = x_center - width / 2, x_center + width / 2
    y_face, y_back = -lateral, -lateral - depth
    return [((x0, y_face), (x1, y_face)), ((x0, y_face), (x0, y_back)), ((x1, y_face), (x1, y_back))]


def test_points_follow_rear_mount_convention() -> None:
    # raw 90 with raw zero 0 is ROS 270 = right side -> y negative
    pts, ros = scan_to_xy(np.array([[90.0, 1000.0], [270.0, 1000.0], [0.0, 1000.0]]), CFG)
    by_ros = {round(a): p for a, p in zip(ros, pts)}
    assert np.allclose(by_ros[270], [0.0, -1.0], atol=1e-9)
    assert np.allclose(by_ros[90], [0.0, 1.0], atol=1e-9)
    assert np.allclose(by_ros[0], [1.0, 0.0], atol=1e-9)


def test_finds_two_car_faces_behind_on_the_right() -> None:
    walls = _car_face(-0.9, 1.2) + _car_face(-2.78, 1.2)       # two cars 1.88 m apart
    pts, _ = scan_to_xy(_scan(walls, noise_mm=10.0), CFG)
    faces = find_faces(extract_segments(pts, CFG), CFG)
    near = [f for f in faces if abs(f.cx + 0.9) < 0.1]
    assert near, [(f.cx, f.cy, f.length) for f in faces]
    f = near[0]
    assert abs(-f.cy - 1.2) < 0.03 and f.tilt_deg < 5 and 0.42 <= f.length <= 0.75


def test_left_wall_and_cross_walls_are_not_faces() -> None:
    walls = [((-2.0, 1.0), (2.0, 1.0)),          # long wall on the LEFT
             ((-1.5, -0.8), (-1.5, -1.6))]       # segment across the travel direction, right
    pts, _ = scan_to_xy(_scan(walls), CFG)
    segs = extract_segments(pts, CFG)
    assert segs                                    # shapes are still extracted
    assert find_faces(segs, CFG) == []


def test_min_valid_drops_own_body_and_wedge_reads_right_abeam() -> None:
    scan = np.array([[88.0, 200.0], [88.5, 1300.0], [10.0, 900.0]])
    assert wedge_min_mm(scan, CFG) == 1300.0       # 200 mm is own body, raw 10 is ROS 350
    pts, _ = scan_to_xy(scan, CFG)
    assert len(pts) == 2


def test_recorder_writes_run_folder(tmp_path) -> None:
    reader = RecordingLidarReader(LidarConfig(port="TEST"))   # never opened
    rec = LidarRunRecorder(RecorderConfig(root_dir=tmp_path, shape=CFG, png_every=1,
                                          pwm_to_mps=lambda pwm: 0.45 if abs(pwm) > 8 else 0.0))
    run = rec.open()
    walls = _car_face(-0.9, 1.2)
    for k in range(3):
        scan = _scan(walls, noise_mm=5.0, seed=k).astype(np.float32)
        t = rec.t0 + 0.25 * (k + 1)
        for i, (a, d) in enumerate(scan):
            reader.measure_queue.append((t - 0.2 + i * 1e-4, i == 0, 15, float(a), float(d)))
        reader.scan_queue.append((t, scan))
        rec.log_frame(k, True, "SEARCH", 0, 150, "test")
        assert rec.poll(reader) is not None
    rec.close(reader)
    for name in ("measures.csv", "scans.csv", "segments.csv", "frames.csv", "scans.npz",
                 "overview.png", "summary.txt", "meta.json"):
        assert (run / name).exists(), name
    assert len(list((run / "topdown").glob("*.png"))) == 3
    summary = (run / "summary.txt").read_text(encoding="utf-8")
    assert "scans 3" in summary and "distinct car faces (seen in >= 2 scans): 1" in summary


def test_left_side_car_flank_is_a_face_only_when_asked() -> None:
    from dataclasses import replace
    walls = [((-1.6, 0.8), (-0.61, 0.8))]                    # 0.99 m flank on the LEFT, behind
    pts, _ = scan_to_xy(_scan(walls, noise_mm=5.0), CFG)
    segs = extract_segments(pts, CFG)
    assert find_faces(segs, CFG) == []                       # default looks right
    left = replace(CFG, face_side="left", face_sector_ros_deg=(85.0, 165.0),
                   face_min_len_m=0.6, face_max_len_m=1.2)
    faces = find_faces(segs, left)
    assert len(faces) == 1 and abs(faces[0].cy - 0.8) < 0.03 and faces[0].length > 0.85
