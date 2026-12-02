"""Single right-side parking-line guide for the first straight (SEARCH).

Replaces the old "two LEFT lines -> vanishing point" heading guide
(``prepare_parking_line_frame`` + ``vanishing_point`` with ``keep_left_ratio``).

Why: the left pair was not reliably visible together, and the vanishing point
only corrects heading (yaw) — it cannot keep the car centred.  One line on the
RIGHT, plus the known bay width, gives both heading AND lateral position:

1. **Detect** (image space): white mask -> Hough inside a RIGHT-side ROI.
   Segment endpoints are projected to a bird's-eye view (BEV), where parallel
   paint really is parallel and distances are metric.  Among the near-vertical
   (= parallel to the driving direction) candidates RIGHT of the car, the one
   CLOSEST to the car centre is chosen and fitted as ``x = slope * y + intercept``
   (BEV pixels, y grows toward the car).
2. **Centre line**: the right line shifted LEFT (into the bay) by
   ``slot_width_m / 2``, perpendicular to the line.  Done in BEV because a fixed
   pixel offset in the perspective image would be wrong at every other depth.
3. **Errors** at the car reference row: ``lateral_m`` (+ = centre line is to the
   right of the car) and ``heading_deg`` (+ = line turns to the right ahead).
   ``steer = sign * (k_lat * lateral + k_head * heading + k_d * d(lateral)/dt)``
   — a PD law; the old guide had only a P term on the VP.
4. **Robustness**: line params are exponentially smoothed; a missing line keeps
   the last estimate ("holding") for up to ``lost_timeout_s``; after that the
   guide reports ``lost`` so the caller stops or slows.

``RightLineGuide.update(frame, now_s)`` -> :class:`RightLineGuideResult`.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

RatioPoint = tuple[float, float]


@dataclass(frozen=True)
class RightLineGuideConfig:
    # --- detection ROI (image ratios). Right side only: the old left ROI is gone.
    roi_left_ratio: float = 0.5          # keep x >= this fraction of the width
    roi_top_ratio: float = 0.20          # drop the top this fraction (far / ceiling)
    white_thresh: int = 180
    hough_threshold: int = 60
    min_line_frac: float = 0.15          # min dash length, fraction of ROI height
    max_gap_px: int = 40
    # Candidate must be parallel to the driving direction IN BEV (deg from vertical).
    max_bev_angle_deg: float = 25.0
    # Segments of one painted line are merged if their x at the car row is this close (m).
    merge_tol_m: float = 0.06

    # --- bird's-eye view.  Four ground points (image ratios: BL, BR, TR, TL) that
    # form a RECTANGLE on the floor, and that rectangle's real width (m).
    bev_enabled: bool = True
    bev_src_bottom_left: RatioPoint = (0.10, 0.98)
    bev_src_bottom_right: RatioPoint = (0.90, 0.98)
    bev_src_top_right: RatioPoint = (0.62, 0.35)
    bev_src_top_left: RatioPoint = (0.38, 0.35)
    bev_width_px: int = 400
    bev_height_px: int = 400
    bev_ground_width_m: float = 1.0      # real distance BL<->BR on the floor
    # Without BEV the offset is applied in image px at the bottom row (approximate).
    no_bev_px_per_m: float = 400.0

    # --- geometry
    slot_width_m: float = 0.95           # PARKING_SLOT_WIDTH (line centre to centre)
    car_center_offset_m: float = 0.0     # camera -> car centreline (+ = camera is right of centre)
    lookahead_ratio: float = 0.0         # error row: 0 = BEV bottom (car), 1 = BEV top

    # --- control (PD).  Flip ``steer_sign`` if it corrects the wrong way.
    k_lateral: float = 120.0             # steer per metre of lateral error
    k_heading: float = 1.5               # steer per degree of heading error
    k_lateral_d: float = 0.0             # steer per (m/s) of lateral error change
    steer_sign: float = 1.0
    steer_limit: int = 60

    # --- filtering / loss handling
    ema_alpha: float = 0.4               # 1 = no smoothing, smaller = smoother
    # 선이 안 보여도 이 시간(초)까지는 마지막 중앙선을 유지("holding"), 넘으면 "lost"
    lost_timeout_s: float = 1.0


@dataclass
class RightLineGuideResult:
    state: str                           # "tracking" | "holding" | "lost"
    steer: int | None                    # None when lost (caller stops/slows)
    lateral_m: float | None = None
    heading_deg: float | None = None
    right_line: tuple[float, float] | None = None   # BEV (slope, intercept): x = slope*y + intercept
    center_line: tuple[float, float] | None = None
    debug: np.ndarray | None = None
    bev_debug: np.ndarray | None = None
    candidates: int = 0


@dataclass
class _Track:
    line: tuple[float, float] | None = None
    last_seen_s: float | None = None
    missed: int = 0
    prev_lat: float | None = None
    prev_t: float | None = None


class RightLineGuide:
    """Stateful guide (smoothing + hold).  Call ``reset()`` when SEARCH restarts."""

    def __init__(self, config: RightLineGuideConfig | None = None):
        self.cfg = config or RightLineGuideConfig()
        self._size: tuple[int, int] | None = None
        self._H = None
        self._Hinv = None
        self.track = _Track()

    def reset(self) -> None:
        self.track = _Track()

    # ------------------------------------------------------------------ geometry
    def _ensure_homography(self, w: int, h: int) -> None:
        if self._size == (w, h):
            return
        c = self.cfg
        self._size = (w, h)
        if not c.bev_enabled:
            self._H = self._Hinv = None
            return
        src = np.float32([
            [c.bev_src_bottom_left[0] * w, c.bev_src_bottom_left[1] * h],
            [c.bev_src_bottom_right[0] * w, c.bev_src_bottom_right[1] * h],
            [c.bev_src_top_right[0] * w, c.bev_src_top_right[1] * h],
            [c.bev_src_top_left[0] * w, c.bev_src_top_left[1] * h],
        ])
        bw, bh = c.bev_width_px, c.bev_height_px
        dst = np.float32([[0, bh - 1], [bw - 1, bh - 1], [bw - 1, 0], [0, 0]])
        self._H = cv2.getPerspectiveTransform(src, dst)
        self._Hinv = cv2.getPerspectiveTransform(dst, src)

    def _px_per_m(self) -> float:
        c = self.cfg
        if c.bev_enabled:
            return (c.bev_width_px - 1) / max(c.bev_ground_width_m, 1e-6)
        return c.no_bev_px_per_m

    def _space_size(self, w: int, h: int) -> tuple[int, int]:
        return (self.cfg.bev_width_px, self.cfg.bev_height_px) if self.cfg.bev_enabled else (w, h)

    def _to_space(self, pts: np.ndarray) -> np.ndarray:
        """Image px -> working space (BEV px, or image px when BEV is off)."""
        if self._H is None:
            return pts.astype(np.float32)
        return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), self._H).reshape(-1, 2)

    def _to_image(self, pts: np.ndarray) -> np.ndarray:
        if self._Hinv is None:
            return pts.astype(np.float32)
        return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), self._Hinv).reshape(-1, 2)

    def _car_x(self, w: int, h: int) -> float:
        """Car centreline x in working space: camera optical axis at the bottom row, minus mount offset."""
        cam = self._to_space(np.float32([[w / 2.0, h - 1.0]]))[0][0]
        return float(cam - self.cfg.car_center_offset_m * self._px_per_m())

    # ------------------------------------------------------------------ main
    def update(self, frame_bgr, now_s: float | None = None, draw: bool = True) -> RightLineGuideResult:
        c = self.cfg
        now = time.monotonic() if now_s is None else float(now_s)
        h, w = frame_bgr.shape[:2]
        self._ensure_homography(w, h)
        sw, sh = self._space_size(w, h)
        ppm = self._px_per_m()
        car_x = self._car_x(w, h)
        y_ref = (sh - 1.0) * (1.0 - min(max(c.lookahead_ratio, 0.0), 1.0))

        measured, n_cand, segs_img = self._detect(frame_bgr, car_x, y_ref, ppm)

        # Exponential smoothing on (slope, intercept) so the target does not jitter.
        tr = self.track
        if measured is not None:
            if tr.line is None:
                tr.line = measured
            else:
                a = c.ema_alpha
                tr.line = (a * measured[0] + (1 - a) * tr.line[0],
                           a * measured[1] + (1 - a) * tr.line[1])
            tr.last_seen_s = now
            tr.missed = 0
            state = "tracking"
        else:
            tr.missed += 1
            timed_out = tr.last_seen_s is None or (now - tr.last_seen_s) > c.lost_timeout_s
            # 짧게 놓치면 마지막 중앙선을 유지 (dash 사이 빈 구간, 반사 등으로 한두 프레임 끊김)
            state = "holding" if (tr.line is not None and not timed_out) else "lost"

        result = RightLineGuideResult(state=state, steer=None, candidates=n_cand)
        if state != "lost" and tr.line is not None:
            slope, icpt = tr.line
            # Perpendicular shift of slot_width/2 to the LEFT (into the bay):
            # for x = slope*y + b, a normal distance d moves b by d*sqrt(1+slope^2).
            shift_px = (c.slot_width_m / 2.0) * ppm * math.sqrt(1.0 + slope * slope)
            center = (slope, icpt - shift_px)
            x_center = center[0] * y_ref + center[1]
            # Perpendicular (not horizontal) distance car -> centre line, in metres.
            lateral_m = (x_center - car_x) / math.sqrt(1.0 + slope * slope) / ppm
            # y grows toward the car, so a line that drifts right AHEAD has slope < 0.
            heading_deg = math.degrees(math.atan(-slope))
            d_term = 0.0
            if tr.prev_lat is not None and tr.prev_t is not None and now > tr.prev_t:
                d_term = (lateral_m - tr.prev_lat) / (now - tr.prev_t)
            tr.prev_lat, tr.prev_t = lateral_m, now
            raw = c.steer_sign * (c.k_lateral * lateral_m + c.k_heading * heading_deg + c.k_lateral_d * d_term)
            result.steer = int(max(-c.steer_limit, min(c.steer_limit, round(raw))))
            result.lateral_m, result.heading_deg = lateral_m, heading_deg
            result.right_line, result.center_line = tr.line, center
        else:
            tr.prev_lat = tr.prev_t = None

        if draw:
            result.debug, result.bev_debug = self._draw(frame_bgr, result, segs_img, car_x, y_ref, sw, sh)
        return result

    def _detect(self, frame_bgr, car_x: float, y_ref: float, ppm: float):
        """Right ROI -> Hough -> BEV -> pick the closest parallel line right of the car."""
        c = self.cfg
        h, w = frame_bgr.shape[:2]
        x0, y0 = int(w * c.roi_left_ratio), int(h * c.roi_top_ratio)
        roi = frame_bgr[y0:h, x0:w]
        if roi.size == 0:
            return None, 0, []
        gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        mask = cv2.inRange(gray, c.white_thresh, 255)
        lines = cv2.HoughLinesP(mask, 1, np.pi / 180.0, c.hough_threshold,
                                minLineLength=max(8, int((h - y0) * c.min_line_frac)),
                                maxLineGap=c.max_gap_px)
        if lines is None:
            return None, 0, []

        cands = []  # (x_at_ref, slope, length, pts_space, seg_img)
        for ln in lines:
            x1, y1, x2, y2 = (float(v) for v in ln[0])
            p = self._to_space(np.float32([[x1 + x0, y1 + y0], [x2 + x0, y2 + y0]]))
            dx, dy = float(p[1][0] - p[0][0]), float(p[1][1] - p[0][1])
            if abs(dy) < 1e-6:
                continue
            ang = abs(math.degrees(math.atan2(dx, dy)))
            ang = min(ang, 180.0 - ang)
            if ang > c.max_bev_angle_deg:
                continue                      # not parallel to the driving direction
            slope = dx / dy
            x_ref = float(p[0][0] + slope * (y_ref - p[0][1]))
            if x_ref <= car_x:
                continue                      # must be on the car's RIGHT
            cands.append((x_ref, slope, math.hypot(dx, dy), p, (x1 + x0, y1 + y0, x2 + x0, y2 + y0)))
        if not cands:
            return None, 0, []

        # Closest to the car wins; dashes of that same paint line (within merge_tol) are fitted together.
        nearest_x = min(cd[0] for cd in cands)
        group = [cd for cd in cands if cd[0] - nearest_x <= c.merge_tol_m * ppm]
        pts = np.concatenate([cd[3] for cd in group], axis=0)
        if len(group) == 1:
            slope = group[0][1]
            icpt = float(pts[0][0] - slope * pts[0][1])
        else:
            # Least squares x = slope*y + icpt (x as a function of y: well conditioned for near-vertical lines).
            A = np.stack([pts[:, 1], np.ones(len(pts))], axis=1)
            slope, icpt = (float(v) for v in np.linalg.lstsq(A, pts[:, 0], rcond=None)[0])
        return (slope, icpt), len(cands), [cd[4] for cd in group]

    # ------------------------------------------------------------------ debug
    def _line_pts_image(self, line, sh: float) -> np.ndarray:
        slope, icpt = line
        ys = np.float32([0.0, sh - 1.0])
        return self._to_image(np.stack([slope * ys + icpt, ys], axis=1))

    def _draw(self, frame_bgr, res: RightLineGuideResult, segs_img, car_x, y_ref, sw, sh):
        c = self.cfg
        h, w = frame_bgr.shape[:2]
        dbg = frame_bgr.copy()
        x0, y0 = int(w * c.roi_left_ratio), int(h * c.roi_top_ratio)
        cv2.rectangle(dbg, (x0, y0), (w - 1, h - 1), (0, 255, 255), 1)        # ROI (yellow)
        for (ax, ay, bx, by) in segs_img:
            cv2.line(dbg, (int(ax), int(ay)), (int(bx), int(by)), (0, 165, 255), 2)  # chosen dashes (orange)

        bev = None
        if self._H is not None:
            bev = cv2.warpPerspective(frame_bgr, self._H, (int(sw), int(sh)))

        def draw_line(line, color):
            p = self._line_pts_image(line, sh)
            cv2.line(dbg, tuple(int(v) for v in p[0]), tuple(int(v) for v in p[1]), color, 2)
            if bev is not None:
                slope, icpt = line
                cv2.line(bev, (int(icpt), 0), (int(slope * (sh - 1) + icpt), int(sh - 1)), color, 2)

        if res.right_line is not None:
            draw_line(res.right_line, (0, 255, 0))                           # right line (green)
        if res.center_line is not None:
            draw_line(res.center_line, (255, 0, 255))                        # target centre (magenta)
        # Car centre (cyan): a vertical line at car_x in BEV, projected back to the image.
        car_line = (0.0, car_x)
        p = self._line_pts_image(car_line, sh)
        cv2.line(dbg, tuple(int(v) for v in p[0]), tuple(int(v) for v in p[1]), (255, 255, 0), 1)
        ref = self._to_image(np.float32([[car_x, y_ref]]))[0]
        cv2.circle(dbg, (int(ref[0]), int(ref[1])), 6, (255, 255, 0), -1)
        if bev is not None:
            cv2.line(bev, (int(car_x), 0), (int(car_x), int(sh - 1)), (255, 255, 0), 1)
            cv2.circle(bev, (int(car_x), int(y_ref)), 6, (255, 255, 0), -1)

        lat = "--" if res.lateral_m is None else f"{res.lateral_m:+.3f}m"
        head = "--" if res.heading_deg is None else f"{res.heading_deg:+.1f}deg"
        steer = "--" if res.steer is None else f"{res.steer:+d}"
        txt = f"{res.state} cand={res.candidates} lat={lat} head={head} steer={steer}"
        for img in (dbg,) + ((bev,) if bev is not None else ()):
            cv2.putText(img, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 0) if res.state == "tracking" else (0, 165, 255) if res.state == "holding"
                        else (0, 0, 255), 1, cv2.LINE_AA)
        return dbg, bev
