"""후방 카메라 지평선 높이(REAR_GUIDE_HORIZON_Y_RATIO) 맞추기.

1. 차를 평행주차칸 윗선(통로와 나란한 긴 흰 선)과 **나란히** 세운다. 그 선이 차 왼쪽,
   후방 영상에서는 오른쪽에 보여야 한다.
2. 실행:  python scripts/rear_horizon_calib.py            (후방 카메라 2번)
          python scripts/rear_horizon_calib.py --index 2 --seconds 8
3. 마지막에 나오는 값을 main.py 의 REAR_GUIDE_HORIZON_Y_RATIO 에 넣는다.

원리: 차가 선과 나란하면 그 선은 화면 가로 중앙에서 지평선과 만난다. 그래서 선이 화면
중앙 x 를 지나는 높이가 곧 지평선이다. 차가 비스듬히 서 있으면 값이 그만큼 틀린다.
차는 움직이지 않는다 (카메라만 연다).
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402

import main  # noqa: E402
from ctrl_zero.camera import CameraConfig, CameraReader  # noqa: E402


def run() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=int, default=main.PARKING_LOGIC_REAR_CAMERA_INDEX)
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--no-display", action="store_true")
    args = p.parse_args()

    cam = CameraReader(CameraConfig(index=args.index, backend=main.CAMERA_BACKEND,
                                    fourcc=main.PARKING_CAMERA_FOURCC))
    cam.open()
    guide = main.build_rear_lane_pair_guide()
    values: list[float] = []
    t_end = time.monotonic() + args.seconds
    try:
        while time.monotonic() < t_end:
            ok, frame = cam.read()
            if not ok or frame is None:
                continue
            res = guide.update(frame, draw=not args.no_display)
            h, w = frame.shape[:2]
            if res.right is not None and abs(res.right[0]) > 1e-3:
                values.append(((w / 2.0 - res.right[1]) / res.right[0]) / h)
            if not args.no_display and res.debug is not None:
                txt = "right line: " + (f"horizon {values[-1]:.3f}" if res.right is not None and values
                                        else "NOT FOUND")
                cv2.putText(res.debug, txt, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.imshow("rear horizon calib", res.debug)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    finally:
        cam.release()
        cv2.destroyAllWindows()
    if len(values) < 10:
        print(f"영상 오른쪽 선을 거의 못 잡았습니다 ({len(values)} 프레임). 선이 보이게 차를 다시 세우세요.")
        return
    med = statistics.median(values)
    spread = statistics.pstdev(values)
    print(f"선이 잡힌 프레임 {len(values)}개, 지평선 높이 중앙값 {med:.3f} (흔들림 {spread:.3f})")
    if not 0.05 <= med <= 0.6:
        print("값이 0.05~0.6 범위를 벗어났습니다. 차가 선과 나란하지 않거나 다른 선을 잡은 것입니다.")
    else:
        print(f"main.py 에 넣을 값:  REAR_GUIDE_HORIZON_Y_RATIO = {med:.2f}")


if __name__ == "__main__":
    run()
