"""모든 카메라를 실시간으로 한 창에 띄워 index를 확인한다.

렌즈를 손으로 가리면 해당 칸이 어두워지므로 전방/후방 카메라 번호를 바로 알 수 있다.
    python scripts\\preview_cameras.py            # index 0~5 검사
    python scripts\\preview_cameras.py --skip 1   # 가상 카메라 등 느린 index 제외
q 또는 Esc로 종료.
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

TILE_W, TILE_H = 480, 360


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-index", type=int, default=5)
    parser.add_argument("--skip", type=int, nargs="*", default=[])
    args = parser.parse_args()

    caps: dict[int, cv2.VideoCapture] = {}
    for i in range(args.max_index + 1):
        if i in args.skip:
            continue
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            caps[i] = cap
            print(f"index {i}: opened")
        else:
            cap.release()
    if not caps:
        print("No camera opened.")
        return

    while True:
        tiles = []
        for i, cap in caps.items():
            ok, frame = cap.read()
            tile = cv2.resize(frame, (TILE_W, TILE_H)) if ok else np.zeros((TILE_H, TILE_W, 3), np.uint8)
            bright = float(tile.mean())
            label = f"index {i}  brightness {bright:.0f}" + ("  <- COVERED?" if bright < 30 else "")
            cv2.rectangle(tile, (0, 0), (TILE_W, 34), (0, 0, 0), -1)
            cv2.putText(tile, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(tile)
        while len(tiles) % 2:
            tiles.append(np.zeros((TILE_H, TILE_W, 3), np.uint8))
        rows = [np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles), 2)]
        cv2.imshow("cameras (q to quit)", np.vstack(rows))
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

    for cap in caps.values():
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
