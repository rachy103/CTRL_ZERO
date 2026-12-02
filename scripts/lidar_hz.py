"""LiDAR 인식 주기(Hz) 측정.

main.py 와 똑같은 LidarReader 로 LiDAR 를 열고, 두 가지를 잰다.

1. 장치 회전 주기 - 한 바퀴(스캔)가 몇 Hz 로 들어오는지, 스캔 간격의 흔들림,
   한 바퀴당 점 개수(-> 각도 해상도), 주차 탐색 섹터(기본 ROS 270~275도)에
   한 바퀴당 점이 몇 개 들어오는지.
2. 메인 루프가 실제로 받는 갱신 - main.py 처럼 read_scan() 을 --poll-hz 로
   부를 때 새 스캔인 비율과, 읽는 순간 스캔이 이미 몇 ms 묵었는지.

  python scripts/lidar_hz.py                  # COM6, 15초
  python scripts/lidar_hz.py --port COM6 --seconds 30
  python scripts/lidar_hz.py --speed-mps 0.45 # 스캔 사이 차가 가는 거리 계산용 속도

차는 움직이지 않는다 (아두이노는 열지 않음). LiDAR 모터만 돈다.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ctrl_zero.lidar import LidarConfig, LidarReader, ros_angle_range  # noqa: E402


@dataclass
class ScanStats:
    """Filled from the reader thread: one row per completed rotation."""

    times: list[float] = field(default_factory=list)
    points: list[int] = field(default_factory=list)
    sector_points: list[int] = field(default_factory=list)


def make_timed_reader(base: type, config: LidarConfig, sector: tuple[float, float],
                      raw_zero: float, min_valid_mm: float):
    """Subclass ``base`` (LidarReader or a fake) so every published scan is timed."""

    class TimedReader(base):
        def __init__(self):
            super().__init__(config)
            self.stats = ScanStats()
            self.connects = 0

        def _connect(self):
            self.connects += 1
            super()._connect()

        def _publish(self, scan):
            now = time.monotonic()
            valid = scan[scan[:, 1] >= min_valid_mm] if min_valid_mm > 0 else scan
            in_sector = ros_angle_range(valid, sector[0], sector[1], raw_zero)
            self.stats.times.append(now)
            self.stats.points.append(int(len(scan)))
            self.stats.sector_points.append(int(len(in_sector)))
            super()._publish(scan)

    return TimedReader()


def _pct(values, q):
    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else float("nan")


def measure(reader, seconds: float, poll_hz: float, spin_up_timeout_s: float = 30.0) -> dict:
    """Run the poll loop like main.py does and return the summary numbers."""
    reader.open()
    try:
        t_open = time.monotonic()
        next_wait_print = t_open + 2.0
        while reader.read_scan() is None:
            now = time.monotonic()
            if now - t_open > spin_up_timeout_s:
                return {"error": f"no scan within {spin_up_timeout_s:.0f} s "
                                 f"(connects={getattr(reader, 'connects', '?')}, "
                                 f"measures={reader.measures_this_connection}, "
                                 f"scans={reader.scans_this_connection})"}
            if now >= next_wait_print:
                print(f"  첫 스캔 대기 {now - t_open:4.1f}s  (connects={getattr(reader, 'connects', '?')}, "
                      f"measures={reader.measures_this_connection})", flush=True)
                next_wait_print += 2.0
            time.sleep(0.05)
        print(f"  첫 스캔까지 {time.monotonic() - t_open:.1f} s", flush=True)
        start_index = len(reader.stats.times)   # ignore spin-up scans
        t0 = time.monotonic()
        polls = new_polls = 0
        ages: list[float] = []
        last_stamp = None
        next_report = t0 + 1.0
        prev_count = start_index
        period = 1.0 / max(poll_hz, 1e-3)
        while time.monotonic() - t0 < seconds:
            now = time.monotonic()
            scan = reader.read_scan()
            with reader._lock:          # diagnostic: when the scan was published
                stamp = reader._latest_scan_time
            if scan is not None:
                polls += 1
                if stamp != last_stamp:
                    new_polls += 1
                    last_stamp = stamp
                ages.append(now - stamp)
            if now >= next_report:
                count = len(reader.stats.times)
                pts = reader.stats.points[-1] if reader.stats.points else 0
                sec = reader.stats.sector_points[-1] if reader.stats.sector_points else 0
                print(f"  t={now - t0:5.1f}s  scans/s={count - prev_count:3d}  "
                      f"points/scan={pts:4d}  sector points={sec:3d}", flush=True)
                prev_count = count
                next_report += 1.0
            time.sleep(max(0.0, period - (time.monotonic() - now)))
        elapsed = time.monotonic() - t0
    finally:
        reader.close()

    times = reader.stats.times[start_index:]
    intervals = [b - a for a, b in zip(times, times[1:])]
    return {
        "elapsed_s": elapsed,
        "scans": len(times),
        "hz": (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else float("nan"),
        "interval_ms": [1000 * x for x in intervals],
        "points": reader.stats.points[start_index:],
        "sector_points": reader.stats.sector_points[start_index:],
        "polls": polls,
        "new_polls": new_polls,
        "age_ms": [1000 * a for a in ages],
        "reconnects": max(0, getattr(reader, "connects", 1) - 1),
    }


def report(r: dict, args) -> None:
    if "error" in r:
        print(f"\n실패: {r['error']}")
        return
    iv, pts, sec, age = r["interval_ms"], r["points"], r["sector_points"], r["age_ms"]
    mean_iv = statistics.fmean(iv) if iv else float("nan")
    mean_pts = statistics.fmean(pts) if pts else float("nan")
    print("\n=== LiDAR 측정 결과 ===")
    print(f"측정 시간 {r['elapsed_s']:.1f} s, 완성된 스캔 {r['scans']} 개, 재연결 {r['reconnects']} 회")
    print(f"회전 주기          : {r['hz']:.2f} Hz  (스캔 간격 평균 {mean_iv:.0f} ms, "
          f"최소 {min(iv, default=float('nan')):.0f} / p95 {_pct(iv, 95):.0f} / 최대 {max(iv, default=float('nan')):.0f} ms)")
    print(f"한 바퀴 점 개수    : 평균 {mean_pts:.0f} (최소 {min(pts, default=0)}, 최대 {max(pts, default=0)})"
          f" -> 각도 해상도 약 {360.0 / mean_pts if mean_pts else float('nan'):.2f} 도")
    zero = sum(1 for s in sec if s == 0)
    print(f"탐색 섹터 ROS {args.sector[0]:g}~{args.sector[1]:g}도 (raw0={args.raw_zero:g}, "
          f">= {args.min_valid_mm:g} mm): 바퀴당 점 평균 {statistics.fmean(sec) if sec else float('nan'):.1f}, "
          f"최소 {min(sec, default=0)}, 점 0개인 바퀴 {zero}/{len(sec)}")
    if r["polls"]:
        print(f"메인 루프 읽기 {args.poll_hz:g} Hz 기준: 새 스캔 비율 {100 * r['new_polls'] / r['polls']:.0f}% "
              f"(나머지는 같은 스캔 재사용), 읽을 때 스캔 나이 평균 {statistics.fmean(age):.0f} ms / "
              f"최대 {max(age):.0f} ms")
    if args.speed_mps > 0 and iv:
        step_cm = args.speed_mps * mean_iv / 10.0
        late_cm = args.speed_mps * (2 * max(iv)) / 10.0
        print(f"속도 {args.speed_mps:g} m/s 기준: 스캔 사이 이동 {step_cm:.1f} cm, "
              f"감지 지연 최악(약 2바퀴) {late_cm:.1f} cm")


def main() -> None:
    p = argparse.ArgumentParser(description="Measure the LiDAR scan rate the way main.py reads it.")
    p.add_argument("--port", default="COM6")
    p.add_argument("--seconds", type=float, default=15.0)
    p.add_argument("--poll-hz", type=float, default=30.0, help="main-loop read rate to simulate")
    p.add_argument("--sector", type=float, nargs=2, default=(270.0, 275.0), metavar=("LO", "HI"),
                   help="ROS sector to count points in (parking search sector)")
    p.add_argument("--raw-zero", type=float, default=0.0,
                   help="raw angle of ROS 0 (rear-mounted parking LiDAR = 0.0, front = 180.0)")
    p.add_argument("--min-valid-mm", type=float, default=350.0,
                   help="drop nearer returns (own body), like PARKING_LIDAR_MIN_VALID_MM")
    p.add_argument("--scan-type", default="normal", choices=("normal", "express"))
    p.add_argument("--speed-mps", type=float, default=0.45, help="car speed for the cm-per-scan line")
    args = p.parse_args()

    cfg = LidarConfig(port=args.port, scan_type=args.scan_type)
    reader = make_timed_reader(LidarReader, cfg, tuple(args.sector), args.raw_zero, args.min_valid_mm)
    print(f"LiDAR {args.port} 여는 중 (모터 가동 ~2 s)... {args.seconds:g} s 측정")
    report(measure(reader, args.seconds, args.poll_hz), args)


if __name__ == "__main__":
    main()
