"""Left + right line guide for the parking first straight (SEARCH).

The car drives down the aisle between two painted lines: one on its LEFT and one
on its RIGHT.  This guide finds exactly one line on each side and keeps the car
on the centre line between them.

Why image space (no bird's-eye view): on a flat floor with a level camera, every
image ROW is one ground depth, and along a row image x is linear in ground
lateral position.  So the midpoint of the two lines on the same row IS the image
of the real centre line — no BEV calibration needed (the BEV version failed
because its source points sat above the floor horizon).

Steps per frame
1. Floor ROI -> top-hat mask (thin paint brighter than the local mat) -> Hough.
2. Keep segments with the right lean per side (left line rises toward the centre
   one way, right line the other) that also run through the vanishing point on
   the horizon (+-vp_tol).  Bay fronts, car outlines, people and mat wrinkles fail.
3. Per side, group dashes of one painted line and take the group with the most
   painted length; least-squares fit ``x = a*y + b``.
4. EMA per line; a missing side is kept for ``hold_s``.
5. Heading: VP x of the two lines, or (one line) where that line crosses the
   learned horizon.  Lateral: "hold_left" keeps the left-line offset the car had
   at the start; "center" drives at ``target_ratio`` between the lines.
   ``steer = sign*(k_lat*lat + k_head*head + k_d*dlat/dt)``.
6. No line for longer than ``lost_timeout_s`` -> "lost" (caller slows/stops).

Checked in closed loop from all four contest start markers (rendered camera +
bicycle model): drift <= 7 mm, heading <= 0.5 deg at the stop point.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

Line = tuple[float, float]  # x = a*y + b, full-frame pixels


@dataclass(frozen=True)
class LanePairGuideConfig:
    # Floor only.  On the real camera the floor ends at ~0.43 of the frame and the far
    # (right) aisle line runs between ~0.50 and ~0.75, so the ROI starts just above it.
    roi_top_ratio: float = 0.45
    roi_bottom_ratio: float = 1.0
    center_gap_ratio: float = 0.0        # ignore a strip this wide (fraction of w) around the centre
    white_thresh: int = 180              # absolute: gray >= this is paint
    # relative: brighter than the local floor by this much (top-hat).  Catches thin /
    # dim lines under uneven light, and suppresses big white blobs (parked car bodies).
    tophat_thresh: int = 22              # 0 = off.  The far right line is only ~30 brighter than the mat
    tophat_kernel_px: int = 21
    hough_threshold: int = 40
    min_line_frac: float = 0.08          # min segment length, fraction of ROI height
    max_gap_px: int = 30
    # Lean from VERTICAL (deg).  Lane lines seen from the car lean 15..70 deg;
    # horizontals (bay fronts) are > 70, vertical edges (poles, car sides) < min.
    min_lean_deg: float = 8.0
    max_lean_deg: float = 72.0
    # Vanishing-point filter: every line parallel to the driving direction passes
    # through the VP on the horizon.  A candidate must cross the horizon row within
    # +-vp_tol_ratio*w of the expected VP x.  Rejects bay fronts, car outlines, people.
    horizon_y_ratio: float = 0.33        # initial horizon (real screenshots: VP at ~0.33; learned when both lines are seen)
    vp_tol_ratio: float = 0.30
    learn_horizon: bool = True
    merge_tol_px: float = 40.0           # dashes of one line: x at ref row within this
    ref_row_ratio: float = 1.0           # where errors are measured (1.0 = bottom row)
    car_center_x_ratio: float = 0.5      # image x of the car centreline (camera mount)
    # Lateral target:
    #   "hold_left": keep the distance to the LEFT line the car had when it started.
    #                The left aisle line is close and always visible from all four start
    #                markers; the parking sequence (stop point, LiDAR-sized straight
    #                reverse) was verified for a straight drive from each marker.
    #   "center"   : drive at target_ratio between the two lines (needs the right line,
    #                which is faint/far from the left start column; falls back to hold_left).
    lateral_mode: str = "hold_left"
    # 0 = on the left line, 1 = on the right line, 0.5 = exact centre (lateral_mode "center").
    target_ratio: float = 0.5

    k_lateral: float = 60.0              # steer per unit normalised lateral error
    k_heading: float = 50.0              # steer per unit normalised VP error (old VP gain)
    k_lateral_d: float = 0.0
    steer_sign: float = 1.0
    steer_limit: int = 60

    ema_alpha: float = 0.4
    hold_s: float = 0.5                  # keep a missing side's last line this long
    lost_timeout_s: float = 1.0          # no line at all for this long -> "lost"
    default_lane_width_ratio: float = 0.9  # lane width at ref row before both sides were ever seen


@dataclass
class LanePairResult:
    state: str                           # "both" | "left_only" | "right_only" | "lost"
    steer: int | None
    lateral: float | None = None         # + = centre is right of the car
    heading: float | None = None         # + = lanes head to the right (VP right of centre)
    left: Line | None = None
    right: Line | None = None
    center: Line | None = None
    vp: tuple[float, float] | None = None
    debug: np.ndarray | None = None
    n_left: int = 0
    n_right: int = 0


class LanePairGuide:
    def __init__(self, config: LanePairGuideConfig | None = None):
        self.cfg = config or LanePairGuideConfig()
        self.reset()

    def reset(self) -> None:
        self.left: Line | None = None
        self.right: Line | None = None
        self.left_t: float | None = None
        self.right_t: float | None = None
        self.lane_width_px: float | None = None
        self.horizon_y: float | None = None    # learned horizon row (px)
        self.vp_x: float | None = None         # last VP x (px)
        self.hold_ref_x: float | None = None   # left line x at the ref row when the car started
        self.prev_lat: float | None = None
        self.prev_t: float | None = None

    # ------------------------------------------------------------------
    def update(self, frame_bgr, now_s: float | None = None, draw: bool = True,
               capture_hold: bool = False) -> LanePairResult:
        """capture_hold=True while the car is NOT yet driving: the current left-line
        position becomes the lateral reference for lateral_mode "hold_left"."""
        c = self.cfg
        now = time.monotonic() if now_s is None else float(now_s)
        h, w = frame_bgr.shape[:2]
        y_ref = (h - 1.0) * c.ref_row_ratio
        car_x = w * c.car_center_x_ratio
        cx = w / 2.0

        y_h = self.horizon_y if self.horizon_y is not None else c.horizon_y_ratio * h
        vp_x_est = self.vp_x if self.vp_x is not None else cx
        segs = self._segments(frame_bgr)
        left_m, left_segs, n_l = self._pick(segs, "left", cx, y_ref, y_h, vp_x_est, w)
        right_m, right_segs, n_r = self._pick(segs, "right", cx, y_ref, y_h, vp_x_est, w)

        # EMA per side (noisy Hough endpoints make the raw fit jitter frame to frame)
        self.left, self.left_t = self._smooth(self.left, self.left_t, left_m, now)
        self.right, self.right_t = self._smooth(self.right, self.right_t, right_m, now)
        left = self.left if self._alive(self.left_t, now) else None
        right = self.right if self._alive(self.right_t, now) else None

        res = LanePairResult(state="lost", steer=None, n_left=n_l, n_right=n_r)
        xl = _x_at(left, y_ref) if left else None
        xr = _x_at(right, y_ref) if right else None
        if left and right and xr - xl > 0.2 * w:
            width = xr - xl
            self.lane_width_px = width if self.lane_width_px is None else 0.8 * self.lane_width_px + 0.2 * width
        width = self.lane_width_px  # None until both lines were seen together
        tr = c.target_ratio

        center = vp = None
        use_lateral = True
        if left and right:
            res.state = "both"
            vp = _intersect(left, right)
            if vp is not None and c.learn_horizon and 0.05 * h < vp[1] < 0.6 * h:
                self.horizon_y = vp[1] if self.horizon_y is None else 0.9 * self.horizon_y + 0.1 * vp[1]
        elif left or right:
            res.state = "left_only" if left else "right_only"
            # Heading still works with ONE line: it crosses the horizon at the VP.
            line = left if left else right
            vp = (_x_at(line, y_h), y_h)

        if left is not None and (capture_hold or (self.hold_ref_x is None and c.lateral_mode == "hold_left")):
            # reference = where the left line is at the start (first sighting if the car
            # was already driving, e.g. --no-arduino starts immediately)
            self.hold_ref_x = _x_at(left, y_ref)

        if c.lateral_mode == "center" and left and right:
            center = (left[0] + tr * (right[0] - left[0]), left[1] + tr * (right[1] - left[1]))
        elif c.lateral_mode == "center" and (left or right) and width is not None:
            line = left if left else right
            off = tr * width if left else -(1.0 - tr) * width
            scale = off / max(y_ref - y_h, 1.0)  # offset grows from 0 at the VP
            center = (line[0] + scale, line[1] - scale * y_h)
        elif c.lateral_mode == "hold_left" and left is not None and self.hold_ref_x is not None:
            # hold_left: lateral error = how far the left line moved from where it was at the start.
            # Car drifts LEFT -> left line moves RIGHT in the image -> positive -> steer right.
            center = (left[0], left[1] + (car_x - self.hold_ref_x))
        elif vp is not None:
            center = left or right   # heading only (no lateral reference yet)
            use_lateral = False

        if vp is not None:
            self.vp_x = vp[0]

        if center is not None:
            lateral = (_x_at(center, y_ref) - car_x) / (w / 2.0) if use_lateral else 0.0
            heading = 0.0 if vp is None else (vp[0] - cx) / (w / 2.0)
            d = 0.0
            if self.prev_lat is not None and self.prev_t is not None and now > self.prev_t:
                d = (lateral - self.prev_lat) / (now - self.prev_t)
            self.prev_lat, self.prev_t = (lateral, now) if use_lateral else (None, None)
            raw = c.steer_sign * (c.k_lateral * lateral + c.k_heading * heading + c.k_lateral_d * d)
            res.steer = int(max(-c.steer_limit, min(c.steer_limit, round(raw))))
            res.lateral, res.heading = (lateral if use_lateral else None), heading
        else:
            self.prev_lat = self.prev_t = None
        res.left, res.right, res.center, res.vp = left, right, center, vp
        if res.state == "lost" and (self.left_t is not None or self.right_t is not None):
            last = max(t for t in (self.left_t, self.right_t) if t is not None)
            if now - last <= c.lost_timeout_s:
                res.state = "holding_none"  # nothing usable now, but not lost long enough to slow
        if draw:
            res.debug = self._draw(frame_bgr, res, left_segs, right_segs, car_x, y_ref)
        return res

    # ------------------------------------------------------------------
    def _segments(self, frame_bgr):
        c = self.cfg
        h, w = frame_bgr.shape[:2]
        y0, y1 = int(h * c.roi_top_ratio), int(h * c.roi_bottom_ratio)
        roi = frame_bgr[y0:y1]
        if roi.size == 0:
            return []
        gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        mask = cv2.inRange(gray, c.white_thresh, 255)
        if c.tophat_thresh > 0:
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (c.tophat_kernel_px, c.tophat_kernel_px))
            tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
            thin = cv2.inRange(tophat, c.tophat_thresh, 255)
            # thin bright paint only: big white blobs (car bodies) are flattened by the top-hat
            mask = thin
        self._last_mask = (mask, y0)
        lines = cv2.HoughLinesP(mask, 1, np.pi / 180.0, c.hough_threshold,
                                minLineLength=max(8, int((y1 - y0) * c.min_line_frac)),
                                maxLineGap=c.max_gap_px)
        out = []
        if lines is None:
            return out
        for ln in lines:
            x1, y1s, x2, y2s = (float(v) for v in ln[0])
            y1s += y0
            y2s += y0
            if y1s > y2s:  # make (x1,y1) the upper end
                x1, y1s, x2, y2s = x2, y2s, x1, y1s
            dy = y2s - y1s
            if dy < 1.0:
                continue
            a = (x2 - x1) / dy  # dx/dy, y downward
            lean = math.degrees(math.atan(abs(a)))
            if not (c.min_lean_deg <= lean <= c.max_lean_deg):
                continue  # horizontal bay paint or vertical edges
            out.append((x1, y1s, x2, y2s, a, math.hypot(x2 - x1, dy)))
        return out

    def _pick(self, segs, side: str, cx: float, y_ref: float, y_h: float, vp_x: float, w: int):
        c = self.cfg
        gap = c.center_gap_ratio * cx
        cands = []
        for s in segs:
            x1, y1, x2, y2, a, length = s
            if abs((x1 + a * (y_h - y1)) - vp_x) > c.vp_tol_ratio * w:
                continue  # does not run toward the vanishing point: not an aisle line
            mid_x = (x1 + x2) / 2.0
            if side == "left":
                # left line: on the left half, and its top end leans toward the centre (a < 0)
                if not (mid_x < cx - gap and a < 0):
                    continue
            else:
                if not (mid_x > cx + gap and a > 0):
                    continue
            x_ref = x2 + a * (y_ref - y2)
            cands.append((abs(x_ref - cx), x_ref, s))
        if not cands:
            return None, [], 0
        # Group dashes of the same painted line (x at the ref row within merge_tol), then
        # pick the group with the most painted length.  Real aisle paint is long and
        # continuous; mat wrinkles, reflections and car outlines give short, scattered bits.
        # Ties go to the group nearer the car centre.
        groups: list[list] = []
        for cd in sorted(cands, key=lambda t: t[0]):
            for gr in groups:
                if abs(cd[1] - gr[0][1]) <= c.merge_tol_px + 0.15 * abs(gr[0][1] - cx):  # far lines extrapolate loosely
                    gr.append(cd)
                    break
            else:
                groups.append([cd])
        best_group = max(groups, key=lambda gr: (sum(t[2][5] for t in gr), -gr[0][0]))
        group = [t[2] for t in best_group]
        pts = np.array([[p[0], p[1]] for s in group for p in ((s[0], s[1]), (s[2], s[3]))], np.float64)
        if len(group) == 1:
            a = group[0][4]
            b = pts[0][0] - a * pts[0][1]
        else:
            A = np.stack([pts[:, 1], np.ones(len(pts))], axis=1)
            a, b = np.linalg.lstsq(A, pts[:, 0], rcond=None)[0]
        return (float(a), float(b)), group, len(cands)

    def _smooth(self, prev: Line | None, prev_t, meas: Line | None, now: float):
        if meas is None:
            return prev, prev_t
        if prev is None or not self._alive(prev_t, now):
            return meas, now
        al = self.cfg.ema_alpha
        return (al * meas[0] + (1 - al) * prev[0], al * meas[1] + (1 - al) * prev[1]), now

    def _alive(self, t, now) -> bool:
        return t is not None and now - t <= self.cfg.hold_s

    # ------------------------------------------------------------------
    def _draw(self, frame_bgr, res: LanePairResult, left_segs, right_segs, car_x, y_ref):
        c = self.cfg
        h, w = frame_bgr.shape[:2]
        dbg = frame_bgr.copy()
        y0 = int(h * c.roi_top_ratio)
        cv2.line(dbg, (0, y0), (w - 1, y0), (0, 255, 255), 1)                     # ROI top (yellow)
        cv2.line(dbg, (int(w / 2), y0), (int(w / 2), h - 1), (0, 255, 255), 1)    # left/right split
        for s in left_segs + right_segs:
            cv2.line(dbg, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), (0, 165, 255), 3)  # chosen dashes
        top = float(y0)
        for line, color in ((res.left, (0, 255, 0)), (res.right, (0, 255, 0)), (res.center, (255, 0, 255))):
            if line is not None:
                cv2.line(dbg, (int(_x_at(line, top)), int(top)), (int(_x_at(line, h - 1)), h - 1), color, 2)
        cv2.line(dbg, (int(car_x), y0), (int(car_x), h - 1), (255, 255, 0), 1)    # car centre (cyan)
        cv2.circle(dbg, (int(car_x), int(min(y_ref, h - 6))), 6, (255, 255, 0), -1)
        if res.vp is not None and 0 <= res.vp[1] < h:
            cv2.circle(dbg, (int(max(0, min(w - 1, res.vp[0]))), int(res.vp[1])), 6, (0, 255, 255), -1)
        lat = "--" if res.lateral is None else f"{res.lateral:+.3f}"
        head = "--" if res.heading is None else f"{res.heading:+.3f}"
        steer = "--" if res.steer is None else f"{res.steer:+d}"
        txt = f"{res.state} L={res.n_left} R={res.n_right} lat={lat} head={head} steer={steer}"
        cv2.putText(dbg, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(dbg, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 0) if res.state == "both" else (0, 165, 255) if res.steer is not None
                    else (0, 0, 255), 1, cv2.LINE_AA)
        return dbg


def _x_at(line: Line, y: float) -> float:
    return line[0] * y + line[1]


def _intersect(l1: Line, l2: Line):
    da = l1[0] - l2[0]
    if abs(da) < 1e-9:
        return None
    y = (l2[1] - l1[1]) / da
    return (l1[0] * y + l1[1], y)
