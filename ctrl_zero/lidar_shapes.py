"""LiDAR scan -> straight line segments -> parked-car faces.

Used by the drive-along recorder (``ctrl_zero/lidar_recorder.py``) and the
offline replay (``scripts/lidar_replay.py``) so both see exactly the same
shapes.

Frame: centred on the LiDAR itself, x forward (car front), y left, metres.
No vehicle-geometry assumption is needed to extract shapes; the car outline
is only drawn for orientation.

ROS angle convention as in ``ctrl_zero/lidar.py``:
``ros = (raw_angle_for_ros_zero_deg - raw) mod 360`` -> forward 0, left 90,
right 270.  The rear-mounted (180 deg rotated) LiDAR uses raw zero = 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ShapeConfig:
    raw_angle_for_ros_zero_deg: float = 0.0
    min_valid_mm: float = 350.0          # own body / adapter returns
    max_range_mm: float = 4000.0
    # Segment extraction (split-and-merge over angle-ordered points).
    jump_m: float = 0.20                 # gap between consecutive points that breaks a surface
    split_tol_m: float = 0.035           # max point-to-chord distance inside one segment
    min_points: int = 4
    min_length_m: float = 0.12
    # Parked-car face = the side of a parked car that faces the aisle, seen on
    # the RIGHT: a straight segment roughly parallel to the direction of travel.
    face_sector_ros_deg: tuple[float, float] = (195.0, 275.0)   # raw 85..165 at raw zero 0
    face_min_len_m: float = 0.42
    face_max_len_m: float = 0.75
    face_max_tilt_deg: float = 20.0
    face_lateral_m: tuple[float, float] = (0.4, 2.6)            # distance to that side
    face_side: str = "right"                                    # "right", "left" or "both"
    # Legacy first-car wedge, recorded for comparison with the face detector.
    wedge_sector_ros_deg: tuple[float, float] = (270.0, 275.0)
    wedge_detect_mm: float = 2500.0


@dataclass(frozen=True)
class Segment:
    x0: float
    y0: float
    x1: float
    y1: float
    n_points: int
    rms_m: float

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def length(self) -> float:
        return math.hypot(self.x1 - self.x0, self.y1 - self.y0)

    @property
    def angle_deg(self) -> float:
        """Direction in [-90, 90): 0 = parallel to the car's x (travel) axis."""
        a = math.degrees(math.atan2(self.y1 - self.y0, self.x1 - self.x0))
        return (a + 90.0) % 180.0 - 90.0

    @property
    def tilt_deg(self) -> float:
        return abs(self.angle_deg)

    @property
    def center_ros_deg(self) -> float:
        return math.degrees(math.atan2(self.cy, self.cx)) % 360.0


def _in_sector(ros_deg: float, sector: tuple[float, float]) -> bool:
    lo, hi = sector[0] % 360.0, sector[1] % 360.0
    a = ros_deg % 360.0
    return lo <= a <= hi if lo <= hi else (a >= lo or a <= hi)


def scan_to_xy(scan: np.ndarray | None, cfg: ShapeConfig) -> tuple[np.ndarray, np.ndarray]:
    """Valid points as (N,2) x/y metres and their ROS angles, ordered by angle.

    The order starts right after the widest angular gap so that a surface is
    never cut by the 0/360 seam.
    """
    if scan is None or len(scan) == 0:
        return np.empty((0, 2)), np.empty(0)
    scan = np.asarray(scan, dtype=float)
    d = scan[:, 1]
    keep = np.isfinite(d) & (d >= max(cfg.min_valid_mm, 1.0)) & (d <= cfg.max_range_mm)
    scan = scan[keep]
    if len(scan) == 0:
        return np.empty((0, 2)), np.empty(0)
    ros = (cfg.raw_angle_for_ros_zero_deg - scan[:, 0]) % 360.0
    order = np.argsort(ros)
    ros, r = ros[order], scan[order, 1] / 1000.0
    if len(ros) > 1:
        gaps = np.diff(np.r_[ros, ros[0] + 360.0])
        start = (int(np.argmax(gaps)) + 1) % len(ros)
        ros, r = np.roll(ros, -start), np.roll(r, -start)
    a = np.radians(ros)
    return np.c_[r * np.cos(a), r * np.sin(a)], ros


def extract_segments(points: np.ndarray, cfg: ShapeConfig) -> list[Segment]:
    """Split-and-merge straight segments from angle-ordered points."""
    if len(points) < cfg.min_points:
        return []
    jumps = np.linalg.norm(np.diff(points, axis=0), axis=1) > cfg.jump_m
    starts = np.r_[0, np.nonzero(jumps)[0] + 1]
    ends = np.r_[starts[1:], len(points)]
    out: list[Segment] = []

    def split(p: np.ndarray) -> None:
        if len(p) < cfg.min_points:
            return
        a, b = p[0], p[-1]
        chord = b - a
        n = float(np.linalg.norm(chord))
        if n < 1e-6:
            return
        dist = np.abs(chord[0] * (p[:, 1] - a[1]) - chord[1] * (p[:, 0] - a[0])) / n
        k = int(np.argmax(dist))
        if dist[k] > cfg.split_tol_m and 0 < k < len(p) - 1:
            split(p[: k + 1])
            split(p[k:])
            return
        c = p.mean(axis=0)
        _, vecs = np.linalg.eigh((p - c).T @ (p - c))
        v = vecs[:, 1]
        t = (p - c) @ v
        resid = (p - c) @ vecs[:, 0]
        p0, p1 = c + v * t.min(), c + v * t.max()
        seg = Segment(float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]),
                      int(len(p)), float(np.sqrt(np.mean(resid ** 2))))
        if seg.length >= cfg.min_length_m:
            out.append(seg)

    for s, e in zip(starts, ends):
        split(points[s:e])
    return out


def find_faces(segments: list[Segment], cfg: ShapeConfig) -> list[Segment]:
    """Segments that look like a parked car's aisle-facing side on the right."""
    faces = []
    lo, hi = cfg.face_lateral_m
    for s in segments:
        if not _in_sector(s.center_ros_deg, cfg.face_sector_ros_deg):
            continue
        if not cfg.face_min_len_m <= s.length <= cfg.face_max_len_m:
            continue
        if s.tilt_deg > cfg.face_max_tilt_deg:
            continue
        lateral = {"right": -s.cy, "left": s.cy}.get(cfg.face_side, abs(s.cy))
        if not lo <= lateral <= hi:
            continue
        faces.append(s)
    return sorted(faces, key=lambda f: f.cx)


def wedge_min_mm(scan: np.ndarray | None, cfg: ShapeConfig) -> float:
    """Nearest valid return in the legacy first-car wedge (inf if none)."""
    if scan is None or len(scan) == 0:
        return float("inf")
    scan = np.asarray(scan, dtype=float)
    d = scan[:, 1]
    ros = (cfg.raw_angle_for_ros_zero_deg - scan[:, 0]) % 360.0
    lo, hi = cfg.wedge_sector_ros_deg
    m = np.isfinite(d) & (d >= cfg.min_valid_mm) & np.array([_in_sector(a, (lo, hi)) for a in ros])
    return float(d[m].min()) if m.any() else float("inf")


# --- drawing ------------------------------------------------------------------

@dataclass(frozen=True)
class TopDownView:
    x_range_m: tuple[float, float] = (-3.6, 2.4)   # back .. forward
    y_range_m: tuple[float, float] = (-3.0, 1.5)   # right .. left
    px_per_m: float = 110.0
    lidar_behind_front_m: float = 0.95             # car outline: LiDAR -> front bumper
    car_length_m: float = 0.99
    car_width_m: float = 0.55


def draw_topdown(points: np.ndarray, segments: list[Segment], faces: list[Segment],
                 cfg: ShapeConfig, view: TopDownView = TopDownView(),
                 lines: list[str] | None = None):
    """Forward = up, left = left.  Returns a BGR image."""
    import cv2

    w = int((view.y_range_m[1] - view.y_range_m[0]) * view.px_per_m)
    h = int((view.x_range_m[1] - view.x_range_m[0]) * view.px_per_m)
    img = np.full((h, w, 3), 24, np.uint8)

    def px(x: float, y: float) -> tuple[int, int]:
        return (int(round((view.y_range_m[1] - y) * view.px_per_m)),
                int(round((view.x_range_m[1] - x) * view.px_per_m)))

    # 0.5 m grid, 1 m lines brighter
    for gx in np.arange(math.ceil(view.x_range_m[0] * 2) / 2, view.x_range_m[1], 0.5):
        c = 70 if abs(gx - round(gx)) < 1e-6 else 42
        cv2.line(img, px(gx, view.y_range_m[0]), px(gx, view.y_range_m[1]), (c, c, c), 1)
    for gy in np.arange(math.ceil(view.y_range_m[0] * 2) / 2, view.y_range_m[1], 0.5):
        c = 70 if abs(gy - round(gy)) < 1e-6 else 42
        cv2.line(img, px(view.x_range_m[0], gy), px(view.x_range_m[1], gy), (c, c, c), 1)

    # sectors: face sector (green, dim) and legacy wedge (orange)
    reach = 4.0
    for sector, col in ((cfg.face_sector_ros_deg, (60, 120, 60)), (cfg.wedge_sector_ros_deg, (0, 140, 255))):
        for a in sector:
            r = math.radians(a)
            cv2.line(img, px(0, 0), px(reach * math.cos(r), reach * math.sin(r)), col, 1)

    # own car outline (LiDAR near the rear bumper)
    f, b = view.lidar_behind_front_m, view.lidar_behind_front_m - view.car_length_m
    hw = view.car_width_m / 2.0
    cv2.rectangle(img, px(f, hw), px(b, -hw), (200, 160, 60), 1)
    cv2.circle(img, px(0, 0), 4, (0, 200, 255), -1)

    for x, y in points:
        cv2.circle(img, px(x, y), 2, (210, 210, 210), -1)
    for s in segments:
        cv2.line(img, px(s.x0, s.y0), px(s.x1, s.y1), (0, 220, 255), 2)
    for i, s in enumerate(faces):
        cv2.line(img, px(s.x0, s.y0), px(s.x1, s.y1), (60, 255, 60), 4)
        cv2.putText(img, f"F{i} x={s.cx:+.2f} d={abs(s.cy):.2f} {s.length:.2f}m",
                    (px(s.cx, s.cy)[0] + 6, px(s.cx, s.cy)[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 255, 60), 1, cv2.LINE_AA)
    for i, text in enumerate(lines or []):
        cv2.putText(img, text, (8, 18 + 17 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (8, 18 + 17 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img
