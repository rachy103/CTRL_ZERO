"""Drive-along LiDAR recorder: raw stream, scans, line segments, car faces, images.

``main.py --mode parking_logic --lidar-record`` (``--drive-only`` turns it on
too) writes one folder per run, ``Log/lidar_<YYYYmmdd_HHMMSS>/``:

* ``measures.csv``  every raw measure as it came off the serial port
                    (t_s, new_scan, quality, raw_angle_deg, distance_mm)
* ``scans.npz``     every completed rotation (what LidarReader published)
* ``scans.csv``     one row per rotation: point counts, legacy wedge distance,
                    segments / faces found, dead-reckoned distance s_m
* ``segments.csv``  every straight segment (LiDAR frame, metres), face flag
* ``frames.csv``    main-loop frames: phase, steer, speed, reason
* ``topdown/``      one top-down PNG per rotation (forward = up)
* ``overview.png``  all rotations stacked along the dead-reckoned path
* ``summary.txt``   scan rate, distinct car faces and their spacing
* ``meta.json``     the shape settings used, so the replay can reproduce them

Time ``t_s`` is seconds since the recorder opened (time.monotonic based).
``s_m`` integrates the commanded PWM through the PWM -> m/s estimate, so it
is only as good as that estimate; it is there to lay the scans side by side.
"""
from __future__ import annotations

import csv
import json
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

from ctrl_zero.lidar import LidarReader
from ctrl_zero.lidar_shapes import (
    Segment,
    ShapeConfig,
    TopDownView,
    draw_topdown,
    extract_segments,
    find_faces,
    scan_to_xy,
    wedge_min_mm,
)


class RecordingLidarReader(LidarReader):
    """LidarReader that also queues every raw measure and every published scan.

    The reader thread only appends to deques (cheap, thread-safe); the main
    loop drains them, so serial draining is not slowed down by file I/O.
    """

    def __init__(self, config):
        super().__init__(config)
        self.measure_queue: deque = deque()
        self.scan_queue: deque = deque()

    def _stream_measures(self, iterator) -> None:
        queue = self.measure_queue

        def stamped():
            for item in iterator:
                queue.append((time.monotonic(), *item))
                yield item

        super()._stream_measures(stamped())

    def _publish(self, scan: np.ndarray) -> None:
        self.scan_queue.append((time.monotonic(), scan))
        super()._publish(scan)


@dataclass
class ScanObservation:
    index: int
    t_s: float
    s_m: float
    state: str
    speed: int
    n_raw: int
    points: np.ndarray
    segments: list[Segment]
    faces: list[Segment]
    wedge_min_mm: float


def process_scan(index: int, t_s: float, s_m: float, scan: np.ndarray, cfg: ShapeConfig,
                 state: str = "", speed: int = 0) -> ScanObservation:
    pts, _ = scan_to_xy(scan, cfg)
    segs = extract_segments(pts, cfg)
    return ScanObservation(index, t_s, s_m, state, speed, int(len(scan)), pts, segs,
                           find_faces(segs, cfg), wedge_min_mm(scan, cfg))


def scan_image(obs: ScanObservation, cfg: ShapeConfig, view: TopDownView):
    wedge = "--" if not np.isfinite(obs.wedge_min_mm) else f"{obs.wedge_min_mm:.0f}mm"
    det = " DETECT" if obs.wedge_min_mm <= cfg.wedge_detect_mm else ""
    lines = [
        f"scan {obs.index}  t={obs.t_s:6.2f}s  s~{obs.s_m:5.2f}m  {obs.state} spd={obs.speed:+d}",
        f"points={len(obs.points)}/{obs.n_raw}  segments={len(obs.segments)}  faces={len(obs.faces)}",
        f"old wedge ROS {cfg.wedge_sector_ros_deg[0]:g}-{cfg.wedge_sector_ros_deg[1]:g}: {wedge}{det}",
    ]
    return draw_topdown(obs.points, obs.segments, obs.faces, cfg, view, lines)


def face_tracks(observations: list[ScanObservation], gap_m: float = 0.35) -> list[dict]:
    """Group face sightings by their position along the path (dead-reckoned).

    Each group is one physical car face seen over several rotations.
    """
    sightings = sorted(
        (o.s_m + f.cx, abs(f.cy), f.length, f.tilt_deg, o.index)
        for o in observations for f in o.faces
    )
    tracks: list[list[tuple]] = []
    for s in sightings:
        if tracks and s[0] - tracks[-1][-1][0] <= gap_m:
            tracks[-1].append(s)
        else:
            tracks.append([s])
    out = []
    for tr in tracks:
        a = np.array([t[:4] for t in tr])
        out.append(dict(along_m=float(np.median(a[:, 0])), lateral_m=float(np.median(a[:, 1])),
                        length_m=float(np.median(a[:, 2])), tilt_deg=float(np.median(a[:, 3])),
                        seen=len(tr), first_scan=int(tr[0][4]), last_scan=int(tr[-1][4])))
    return out


def summarize(observations: list[ScanObservation], cfg: ShapeConfig) -> str:
    if not observations:
        return "no scans recorded\n"
    t = np.array([o.t_s for o in observations])
    hz = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else float("nan")
    pts = np.array([len(o.points) for o in observations])
    with_face = sum(1 for o in observations if o.faces)
    lines = [
        f"scans {len(observations)} over {t[-1] - t[0]:.1f} s -> {hz:.2f} Hz",
        f"valid points per scan: mean {pts.mean():.0f}, min {pts.min()}, max {pts.max()}",
        f"scans with >= 1 car face: {with_face}/{len(observations)}",
    ]
    first = next((o for o in observations if o.wedge_min_mm <= cfg.wedge_detect_mm), None)
    lines.append("old wedge first detection: "
                 + ("never" if first is None else
                    f"scan {first.index}, t={first.t_s:.2f}s, s~{first.s_m:.2f} m, {first.wedge_min_mm:.0f} mm"))
    tracks = [tr for tr in face_tracks(observations) if tr["seen"] >= 2]
    lines.append(f"distinct car faces (seen in >= 2 scans): {len(tracks)}")
    prev = None
    for i, tr in enumerate(tracks):
        gap = "" if prev is None else f"  gap from previous {tr['along_m'] - prev:+.2f} m"
        lines.append(f"  face {i}: along s~{tr['along_m']:.2f} m, lateral {tr['lateral_m']:.2f} m, "
                     f"length {tr['length_m']:.2f} m, tilt {tr['tilt_deg']:.1f} deg, "
                     f"seen {tr['seen']}x (scans {tr['first_scan']}-{tr['last_scan']}){gap}")
        prev = tr["along_m"]
    lines.append("(along/gap use the dead-reckoned s_m: commanded PWM -> m/s estimate)")
    return "\n".join(lines) + "\n"


def overview_image(observations: list[ScanObservation], cfg: ShapeConfig, px_per_m: float = 70.0):
    """All scans laid along the dead-reckoned path. Travel = left -> right, left side up."""
    import cv2

    if not observations:
        return np.zeros((100, 400, 3), np.uint8)
    xs = [o.s_m + p[0] for o in observations for p in o.points] or [0.0]
    x0, x1 = min(xs) - 0.3, max(xs) + 0.3
    y0, y1 = -3.2, 1.8
    w = int((x1 - x0) * px_per_m) + 1
    h = int((y1 - y0) * px_per_m) + 1
    img = np.full((h, w, 3), 24, np.uint8)

    def px(x, y):
        return int(round((x - x0) * px_per_m)), int(round((y1 - y) * px_per_m))

    for gx in np.arange(np.ceil(x0), x1, 1.0):
        cv2.line(img, px(gx, y0), px(gx, y1), (55, 55, 55), 1)
        cv2.putText(img, f"{gx:.0f}m", (px(gx, y0)[0] + 2, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    (120, 120, 120), 1, cv2.LINE_AA)
    for gy in np.arange(np.ceil(y0), y1, 1.0):
        cv2.line(img, px(x0, gy), px(x1, gy), (55, 55, 55), 1)
    path = [px(o.s_m, 0.0) for o in observations]
    for a, b in zip(path, path[1:]):
        cv2.line(img, a, b, (200, 160, 60), 1)
    for o in observations:
        for x, y in o.points:
            cv2.circle(img, px(o.s_m + x, y), 1, (170, 170, 170), -1)
    for o in observations:
        for f in o.faces:
            cv2.line(img, px(o.s_m + f.x0, f.y0), px(o.s_m + f.x1, f.y1), (60, 255, 60), 2)
    first = next((o for o in observations if o.wedge_min_mm <= cfg.wedge_detect_mm), None)
    if first is not None:
        cv2.line(img, px(first.s_m, y0), px(first.s_m, y1), (0, 140, 255), 1)
        cv2.putText(img, "old wedge detect", (px(first.s_m, y1)[0] + 3, 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (0, 140, 255), 1, cv2.LINE_AA)
    for i, tr in enumerate(t for t in face_tracks(observations) if t["seen"] >= 2):
        cv2.putText(img, f"F{i} {tr['along_m']:.2f}m", px(tr["along_m"], -tr["lateral_m"] - 0.25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 255, 60), 1, cv2.LINE_AA)
    cv2.putText(img, "x = dead-reckoned distance (commanded PWM), y = left. grey: LiDAR points, green: car faces",
                (6, 14 if first is None else 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return img


@dataclass
class RecorderConfig:
    root_dir: Path
    shape: ShapeConfig = field(default_factory=ShapeConfig)
    view: TopDownView = field(default_factory=TopDownView)
    png_every: int = 1                      # 0 = no per-scan PNG
    pwm_to_mps: Callable[[int], float] | None = None
    meta: dict = field(default_factory=dict)


class LidarRunRecorder:
    def __init__(self, config: RecorderConfig):
        self.config = config
        self.dir: Path | None = None
        self.t0 = 0.0
        self.s_m = 0.0
        self._last_frame_t: float | None = None
        self._last_speed = 0
        self._state = ""
        self.observations: list[ScanObservation] = []
        self._raw_scans: list[tuple[float, np.ndarray]] = []
        self._files: dict = {}
        self._writers: dict = {}
        self._last_flush = 0.0
        self.latest_image = None

    # --- lifecycle -----------------------------------------------------------
    def open(self) -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = Path(self.config.root_dir) / f"lidar_{stamp}"
        (self.dir / "topdown").mkdir(parents=True, exist_ok=True)
        self.t0 = time.monotonic()
        heads = {
            "measures": ["t_s", "new_scan", "quality", "raw_angle_deg", "distance_mm"],
            "scans": ["scan", "t_s", "s_m", "state", "cmd_speed", "n_raw", "n_valid", "n_segments",
                      "n_faces", "wedge_min_mm", "wedge_detect", "faces_cx_cy_len_tilt"],
            "segments": ["scan", "t_s", "seg", "x0", "y0", "x1", "y1", "cx", "cy", "length_m",
                         "angle_deg", "n_points", "rms_m", "is_face"],
            "frames": ["t_s", "frame", "drive_started", "state", "steer", "speed", "reason", "s_m"],
        }
        for name, head in heads.items():
            f = open(self.dir / f"{name}.csv", "w", newline="", encoding="utf-8")
            self._files[name] = f
            self._writers[name] = csv.writer(f)
            self._writers[name].writerow(head)
        meta = dict(self.config.meta)
        meta.update(started=datetime.now().isoformat(timespec="seconds"),
                    shape=asdict(self.config.shape), view=asdict(self.config.view),
                    frame="LiDAR-centred, x forward, y left, metres")
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[lidar-record] recording to {self.dir}", flush=True)
        return self.dir

    def close(self, reader: RecordingLidarReader | None = None) -> None:
        if self.dir is None:
            return
        if reader is not None:
            self.poll(reader)
        cfg = self.config
        if self._raw_scans:
            np.savez_compressed(
                self.dir / "scans.npz",
                t_s=np.array([t for t, _ in self._raw_scans]),
                **{f"scan_{i:05d}": s for i, (_, s) in enumerate(self._raw_scans)},
            )
        import cv2

        cv2.imwrite(str(self.dir / "overview.png"), overview_image(self.observations, cfg.shape))
        text = summarize(self.observations, cfg.shape)
        (self.dir / "summary.txt").write_text(text, encoding="utf-8")
        for f in self._files.values():
            f.close()
        print("[lidar-record] saved " + str(self.dir) + "\n" + text, flush=True)
        self.dir = None

    # --- per frame -----------------------------------------------------------
    def log_frame(self, frame: int, drive_started: bool, state: str, steer: int, speed: int,
                  reason: str) -> None:
        """Call once per main-loop frame with the command actually sent."""
        if self.dir is None:
            return
        now = time.monotonic()
        if self._last_frame_t is not None and self.config.pwm_to_mps is not None:
            v = self.config.pwm_to_mps(self._last_speed)
            self.s_m += (v if self._last_speed >= 0 else -v) * (now - self._last_frame_t)
        self._last_frame_t, self._last_speed, self._state = now, int(speed), state
        self._writers["frames"].writerow([f"{now - self.t0:.4f}", frame, int(drive_started), state,
                                          steer, speed, reason, f"{self.s_m:.4f}"])

    def poll(self, reader: RecordingLidarReader):
        """Drain the reader queues; returns the newest top-down image (or None)."""
        if self.dir is None or reader is None:
            return None
        cfg = self.config
        w = self._writers
        mq = reader.measure_queue
        while mq:
            t, new_scan, quality, angle, dist = mq.popleft()
            w["measures"].writerow([f"{t - self.t0:.5f}", int(bool(new_scan)), quality,
                                    f"{angle:.3f}", f"{dist:.1f}"])
        image = None
        sq = reader.scan_queue
        now = time.monotonic()
        while sq:
            t_pub, scan = sq.popleft()
            t_rel = t_pub - self.t0
            # position at publish time: s_m is the position at the last frame,
            # shift it by the current speed over (t_pub - last frame time)
            v = cfg.pwm_to_mps(self._last_speed) if cfg.pwm_to_mps else 0.0
            ref_t = self._last_frame_t if self._last_frame_t is not None else t_pub
            s_scan = self.s_m + (v if self._last_speed >= 0 else -v) * (t_pub - ref_t)
            idx = len(self.observations)
            obs = process_scan(idx, t_rel, s_scan, scan, cfg.shape, self._state, self._last_speed)
            self.observations.append(obs)
            self._raw_scans.append((t_rel, np.asarray(scan, dtype=np.float32)))
            face_ids = {id(f) for f in obs.faces}
            w["scans"].writerow([
                idx, f"{t_rel:.4f}", f"{s_scan:.4f}", obs.state, obs.speed, obs.n_raw, len(obs.points),
                len(obs.segments), len(obs.faces),
                "" if not np.isfinite(obs.wedge_min_mm) else f"{obs.wedge_min_mm:.1f}",
                int(obs.wedge_min_mm <= cfg.shape.wedge_detect_mm),
                ";".join(f"{f.cx:.3f}:{f.cy:.3f}:{f.length:.3f}:{f.tilt_deg:.1f}" for f in obs.faces),
            ])
            for k, s in enumerate(obs.segments):
                w["segments"].writerow([
                    idx, f"{t_rel:.4f}", k, f"{s.x0:.4f}", f"{s.y0:.4f}", f"{s.x1:.4f}", f"{s.y1:.4f}",
                    f"{s.cx:.4f}", f"{s.cy:.4f}", f"{s.length:.4f}", f"{s.angle_deg:.2f}",
                    s.n_points, f"{s.rms_m:.4f}", int(id(s) in face_ids),
                ])
            image = scan_image(obs, cfg.shape, cfg.view)
            if cfg.png_every > 0 and idx % cfg.png_every == 0:
                import cv2

                cv2.imwrite(str(self.dir / "topdown" / f"scan_{idx:05d}.png"), image)
        if now - self._last_flush > 1.0:
            for f in self._files.values():
                f.flush()
            self._last_flush = now
        if image is not None:
            self.latest_image = image
        return image
