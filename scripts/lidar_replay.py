"""Re-analyse a recorded LiDAR run without driving again.

Reads a folder written by ``main.py --mode parking_logic --lidar-record`` (or
``--drive-only``), re-runs the segment / car-face extraction with the same or
changed settings, and writes fresh top-down PNGs, overview.png and summary.txt
into ``<run>/replay_<time>/``.

  python scripts/lidar_replay.py Log/lidar_20261201_153000
  python scripts/lidar_replay.py Log/lidar_... --tol 0.05 --face-min-len 0.35
  python scripts/lidar_replay.py Log/lidar_... --show      # step through (space/a/d, q)

Settings not given on the command line come from the run's meta.json, so a
plain replay reproduces what was seen live.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import fields, replace
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ctrl_zero.lidar_recorder import overview_image, process_scan, scan_image, summarize  # noqa: E402
from ctrl_zero.lidar_shapes import ShapeConfig, TopDownView  # noqa: E402


def load_meta(run: Path) -> tuple[ShapeConfig, TopDownView]:
    meta_path = run / "meta.json"
    if not meta_path.exists():
        return ShapeConfig(), TopDownView()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    def build(cls, data):
        names = {f.name for f in fields(cls)}
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in (data or {}).items() if k in names}
        return cls(**kw)

    return build(ShapeConfig, meta.get("shape")), build(TopDownView, meta.get("view"))


def load_scans(run: Path) -> list[tuple[float, np.ndarray]]:
    """(t_s, [[raw_angle_deg, distance_mm], ...]) per rotation."""
    npz = run / "scans.npz"
    if npz.exists():
        data = np.load(npz)
        t = data["t_s"]
        return [(float(t[i]), data[f"scan_{i:05d}"]) for i in range(len(t))]
    # fallback (run was cut short before scans.npz was written): rebuild the
    # rotations from the raw stream exactly like LidarReader does
    scans, cur, t_new = [], [], None
    with open(run / "measures.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["new_scan"] == "1":
                if len(cur) > 10 and t_new is not None:
                    scans.append((t_new, np.array(cur, dtype=np.float32)))
                cur, t_new = [], float(row["t_s"])
            d = float(row["distance_mm"])
            if d > 0:
                cur.append((float(row["raw_angle_deg"]), d))
    return scans


def load_scan_context(run: Path) -> dict[int, tuple[float, str, int]]:
    """scan index -> (s_m, state, cmd_speed) from scans.csv, if present."""
    out = {}
    path = run / "scans.csv"
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out[int(row["scan"])] = (float(row["s_m"]), row["state"], int(row["cmd_speed"]))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Replay a recorded LiDAR run with (changed) shape settings.")
    p.add_argument("run", type=Path, help="Log/lidar_<time> folder")
    p.add_argument("--every", type=int, default=1, help="write every Nth scan as PNG (0 = none)")
    p.add_argument("--show", action="store_true", help="step through scans in a window")
    p.add_argument("--raw-zero", type=float)
    p.add_argument("--min-valid-mm", type=float)
    p.add_argument("--jump", type=float, help="surface break distance (m)")
    p.add_argument("--tol", type=float, help="split tolerance (m)")
    p.add_argument("--min-points", type=int)
    p.add_argument("--face-sector", type=float, nargs=2, metavar=("LO", "HI"), help="ROS deg")
    p.add_argument("--face-min-len", type=float)
    p.add_argument("--face-max-len", type=float)
    p.add_argument("--face-max-tilt", type=float)
    p.add_argument("--face-lateral", type=float, nargs=2, metavar=("MIN", "MAX"))
    args = p.parse_args()

    run = args.run
    cfg, view = load_meta(run)
    overrides = {
        "raw_angle_for_ros_zero_deg": args.raw_zero, "min_valid_mm": args.min_valid_mm,
        "jump_m": args.jump, "split_tol_m": args.tol, "min_points": args.min_points,
        "face_sector_ros_deg": tuple(args.face_sector) if args.face_sector else None,
        "face_min_len_m": args.face_min_len, "face_max_len_m": args.face_max_len,
        "face_max_tilt_deg": args.face_max_tilt,
        "face_lateral_m": tuple(args.face_lateral) if args.face_lateral else None,
    }
    cfg = replace(cfg, **{k: v for k, v in overrides.items() if v is not None})

    scans = load_scans(run)
    ctx = load_scan_context(run)
    observations = []
    for i, (t, scan) in enumerate(scans):
        s_m, state, speed = ctx.get(i, (0.0, "", 0))
        observations.append(process_scan(i, t, s_m, scan, cfg, state, speed))

    out = run / f"replay_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    (out / "topdown").mkdir(parents=True, exist_ok=True)
    import cv2

    if args.every > 0:
        for obs in observations[:: args.every]:
            cv2.imwrite(str(out / "topdown" / f"scan_{obs.index:05d}.png"), scan_image(obs, cfg, view))
    cv2.imwrite(str(out / "overview.png"), overview_image(observations, cfg))
    text = summarize(observations, cfg)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    (out / "settings.json").write_text(json.dumps({k: v for k, v in cfg.__dict__.items()}, indent=2),
                                       encoding="utf-8")
    print(f"replayed {len(observations)} scans -> {out}\n{text}")

    if args.show and observations:
        i = 0
        while True:
            cv2.imshow("lidar replay (a/d = prev/next, space = play, q = quit)",
                       scan_image(observations[i], cfg, view))
            k = cv2.waitKey(0) & 0xFF
            if k == ord("q") or k == 27:
                break
            if k == ord("a"):
                i = max(0, i - 1)
            elif k == ord(" "):
                while i < len(observations) - 1:
                    i += 1
                    cv2.imshow("lidar replay (a/d = prev/next, space = play, q = quit)",
                               scan_image(observations[i], cfg, view))
                    if (cv2.waitKey(250) & 0xFF) in (ord(" "), ord("q")):
                        break
            else:
                i = min(len(observations) - 1, i + 1)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
