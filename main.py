from __future__ import annotations

import argparse
from datetime import datetime
import math
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import cv2

from ctrl_zero.arduino import ArduinoConfig, ArduinoMotorController, format_serial_ports
from ctrl_zero.camera import CameraConfig, CameraReader
from ctrl_zero.common import clamp
from ctrl_zero.control import DriveCommand, DriveConfig, DriveController
from ctrl_zero.lidar import LidarConfig, LidarReader, ObstacleDecision, analyze_obstacles
from ctrl_zero.lidar_recorder import LidarRunRecorder, RecorderConfig, RecordingLidarReader
from ctrl_zero.lidar_shapes import ShapeConfig, TopDownView
from ctrl_zero.logger import DriveLogger, LogConfig
from ctrl_zero.obstacles import ContestObstacleMission, ContestObstacleMissionConfig, lock_lane_detection
from ctrl_zero.parking_logic import ParkingLogicConfig, ParkingLogicMission
from ctrl_zero.parking_parallel import ParallelParkingConfig, ParallelParkingMission
from ctrl_zero.parking_timed import TimedParkingConfig, TimedParkingMission
from ctrl_zero.vision.parking_line import (
    ParkingLineConfig,
    _scan_far_y,
    prepare_infinite_lane_frame,
    prepare_parking_line_frame,
    vanishing_point,
)
from ctrl_zero.vision.parking_slot import ParkingSlotDetector, best_slot
from ctrl_zero.vision.right_line_guide import RightLineGuide, RightLineGuideConfig
from ctrl_zero.vision.lane_pair_guide import LanePairGuide, LanePairGuideConfig
from ctrl_zero.safety import SafetyDecision, build_safety_decision
from ctrl_zero.traffic_light import TrafficLightLatch, traffic_light_meets_stop_width, traffic_light_object
from ctrl_zero.ui import draw_status
from ctrl_zero.vision.device import describe_device, is_gpu, resolve_device, resolve_model_path
from ctrl_zero.vision.stop_line import StopLineConfig, detect_stop_line, draw_stop_line, stop_line_reached
from ctrl_zero.vision.preprocess import BirdEyeConfig, LanePreprocessor, ROICropConfig


# =============================================================================
# USER TUNING PARAMETERS
# 이 영역만 수정해도 카메라, 라이다, Arduino, 모델, 조향/속도 튜닝을 바꿀 수 있게 둡니다.
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent
IS_WINDOWS = sys.platform == "win32"

# Runtime mode: "vision"은 모터 미출력, "manual"은 키보드 수동, "auto"는 차선+라이다 자동 주행입니다.
RUN_MODE = "auto"
LANE_BACKEND = "yolo"

# -----------------------------------------------------------------------------
# 수직주차(--mode parking_logic) 튜닝 상수 — 실차/시뮬레이션에서 맞출 값은 여기만.
# 시퀀스: 직진(첫 차 감지) -> 정지점까지 직진 -> 정지(바퀴 우측 미리 꺾기)
#         -> 우 풀락 후진 ~90도(꼬리가 칸으로 바로 진입) -> 조향 0 직선 후진 -> 정지 유지
# 오른쪽 후진 뒤 "직진 -> 후진" 보정은 없다(앞쪽 수평주차 라인을 밟지 않도록).
# 거리(m)는 PWM->속도 추정값(PARKING_SPEED_MPS_AT_255, 아래 LiDAR 블록)으로 시간 변환된다.
#
# 기본값 유도(규정 도면 기준 sim/parking_scenario.py: 칸 폭 0.94 m, 주차 차량 폭 0.55 m,
# 축간거리 0.603 m, 최대조향 18.08도 -> 최소회전반경 R = 1.847 m, LiDAR = 뒷범퍼,
# 뒷차축 뒤 0.149 m). 운동학 시뮬레이션(시작 마커 4곳 x 장애물 배치 2가지 = 8경우):
#   정지 거리 3.10 m -> 8경우 모두 칸 안, 충돌 없음, 칸 중심 대비 x 오차 -2~+1 cm, 각도 90도.
#   현재 값 2.30 m -> 8경우 모두 칸 중심보다 78~81 cm 입구 쪽(첫 차 쪽)에서 끝나 첫 차와 충돌.
#   (2026-11-27 재검증. 실차 속도가 PWM->속도 추정과 다르면 실제 거리도 달라진다.)
# -----------------------------------------------------------------------------
# [직진 정지 거리] 첫 차 감지 순간부터 뒷차축이 더 가는 거리(m).
#   = 첫 차 앞 모서리 -> 목표 칸 중심(0.275 + 0.94, ) + 곡선 후진의 통로 방향 이동(R)
#     - LiDAR~뒷차축(0.149) + LiDAR 감지 각도(5도) 보정(~0.1)  ≈ 3.02 (시뮬레이션 최적 3.10)
#   주차 후 차가 칸 중심보다 입구 쪽(첫 차 쪽)에 있으면 늘리고, 반대쪽이면 줄인다(1:1).
#   시간 = 이 거리 / PARKING_LOGIC_FORWARD_AFTER_DETECT_SPEED 의 추정 속도.
PARKING_LOGIC_STOP_AFTER_DETECT_M = 2.3   # 2026-11-27 실차: 왼쪽 대각선으로 삐딱 -> 2.3에서 +0.1
# [조향각] 곡선 후진 조향(+100 = 오른쪽 최대 = 바퀴 18.1도). 줄이면 회전반경이 커져
#   칸 안으로 더 깊이/더 뒤로 들어가므로 아래 두 거리도 같이 다시 맞춰야 한다.
PARKING_LOGIC_ARC_STEER = 100
# [곡선 후진 거리] 우 풀락 후진 거리(m). 90도 회전 = R x pi/2 = 2.90.
#   주차 후 차가 칸과 비스듬하면: 꼬리가 진행방향 쪽으로 돌았으면(덜 돔) 늘리고,
#   반대로 더 돌았으면 줄인다.
PARKING_LOGIC_ARC_BACK_M = 2.6   # 2026-11-27 실차: 왼쪽 대각선으로 삐딱 -> 2.90에서 -0.1 (약 3도 덜 돎)
# [직선 후진 거리] 곡선 후진 뒤 조향 0으로 똑바로 후진하는 거리(m).
#   PARKING_LOGIC_STRAIGHT_BACK_FROM_LIDAR=True면 첫 차를 지날 때 LiDAR로 잰 측면 거리로
#   자동 계산하고(시작 위치 좌/우 열 차이 흡수: 0.05~0.34 m), 측정 실패 시 이 값을 쓴다.
PARKING_LOGIC_STRAIGHT_BACK_M = 0.20
PARKING_LOGIC_STRAIGHT_BACK_FROM_LIDAR = True
# 자동 계산 목표: 뒷차축이 주차 차량 앞면보다 이만큼 칸 안쪽에 오도록(m).
#   칸 안에 완전히 들어가는 범위 0.64~1.00, 가운데 0.82. 더 깊게 = 늘림.
PARKING_LOGIC_PARK_DEPTH_M = 0.82
# LiDAR 측면 거리가 이 범위(m)를 벗어나면 잘못 잰 것으로 보고 고정값을 쓴다
# (규정 배치 기준 실제 값 1.08~1.37). 자동 계산 직선 후진은 최대 이 거리(m)로 제한.
PARKING_LOGIC_LATERAL_VALID_M = (0.8, 1.8)
PARKING_LOGIC_STRAIGHT_BACK_MAX_M = 0.6
# 속도(PWM, +전진/-후진)와 정지 시간.
PARKING_LOGIC_FORWARD_SPEED = 150          # 첫 직진(SEARCH)
# 첫 차 감지 후 정지점까지 직진(FORWARD_AFTER_DETECT) 속도. 기본 = 첫 직진 속도.
# 바꿔도 정지 거리(STOP_AFTER_DETECT_M)는 유지되도록 시간이 이 속도로 다시 계산된다.
PARKING_LOGIC_FORWARD_AFTER_DETECT_SPEED = PARKING_LOGIC_FORWARD_SPEED
PARKING_LOGIC_ARC_SPEED = -150             # 우 풀락 곡선 후진
PARKING_LOGIC_STRAIGHT_BACK_SPEED = -80    # 조향 0 직선 후진
PARKING_LOGIC_STOP_PAUSE_S = 1.0           # 정지점에서 서서 바퀴를 우측으로 미리 꺾는 시간
# 차량 기하(회전반경 계산용).
PARKING_WHEELBASE_M = 0.603
PARKING_MAX_STEER_DEG = 18.08

# --- 주차 이후: PARK_HOLD(정지) -> EXIT_APPROACH(직진 전진) -> EXIT_RIGHT(우 조향 전진)
#     -> EXIT_STRAIGHT -> 다음 주행 ---  (출차 값은 parking_logic 전용, parking_sim과 공유 안 함)
# 출구는 오른쪽(처음 진행하던 방향). 예전 출차 로직 값을 초기값으로 사용:
# 조향 +100, 속도 150(예전 TURN/EXIT 속도). 예전에는 정차 4초 -> 직진 2초 -> 우 풀락
# 7.5초 순서였지만, 지금은 차가 칸 안에서 똑바로(90도) 서므로 우 풀락으로 정확히 90도
# 돌리는 거리(R x pi/2 = 2.90 m)로 맞췄다. 운동학 시뮬레이션(규정 배치, 장애물 2가지 x
# 주차 깊이 3가지): 옆 차와 최소 9~16 cm 간격, 통로 반대편(수평주차 쪽) 경계까지 23~52 cm
# 여유, 최종 진행방향 = 처음 진행방향(180도)으로 통로 위 처음 주행선 근처에 선다.
# [출차 직진] 칸에서 조향 0으로 먼저 전진하는 거리(m). 0이면 건너뛰고 바로 우회전(예전 동작).
#   늘리면 우회전이 통로 안쪽 깊은 곳에서 시작해 회전 후 왼쪽(통로 반대편) 차선에 가까워진다.
#   운동학 시뮬레이션(규정 맵, 주차 위치 = 칸 중심·깊이 0.82): 0.1 m 늘릴 때마다 회전 후
#   차체 왼쪽~왼쪽 차선 안쪽 간격이 10 cm 줄어든다. 회전 중엔 앞 왼쪽 모서리가 더 바깥으로
#   나가서(약 15 cm) 0.0 -> 회전 후 49 cm(회전 중 최소 35 cm), 0.2 -> 29 cm(14.5 cm),
#   0.3 -> 19 cm(4.5 cm), 0.4 -> 선을 밟음.
PARKING_LOGIC_EXIT_APPROACH_M = 0.2
PARK_HOLD_SEC = 5.5          # 주차 완료 후 정지 시간(초): 속도 0, 조향 0 (sleep 없이 경과 시간 체크)
EXIT_RIGHT_STEER = 100       # 출차 1단계 조향(+100 = 우 최대)
# 출차 1단계(우회전 전진) 거리 = 후진 곡선 거리. PARKING_LOGIC_ARC_BACK_M 하나만 튜닝하면 된다.
EXIT_RIGHT_DIST = PARKING_LOGIC_ARC_BACK_M   # 출차 1단계 전진 거리(m)
# 출차 직진(주차칸에서 빠져나오는 직진 + 우회전 뒤 직진) 조향. 전진 직진이므로 탐색 직진과
# 같은 보정값(PARKING_LOGIC_SEARCH_STEER, 파일 아래쪽 정의)을 쓴다. 후진 직진은 0 그대로.
# -16 = 2026-12-02 주행에서 후방 가이드로 5.9초 똑바로 갔을 때 실제로 나간 조향의 평균(-15.8).
PARKING_LOGIC_EXIT_STRAIGHT_STEER = -16
EXIT_STRAIGHT_DIST = 1.5     # 출차 2단계 조향 0 직진 거리(m). 0이면 건너뛰고 바로 EXIT_DONE
EXIT_SPEED = 150             # 출차 전진 PWM
# --- 출차 직진: 후방카메라로 조향, 전방카메라로 정지 ---------------------------------
# True: 우회전 뒤 직진 구간에서
#   조향 = 후방카메라 두 선 가이드(+ PARKING_LOGIC_EXIT_STRAIGHT_STEER),
#   정지 = 전방카메라에 흰색 가로선이 EXIT_STOP_FAR_Y_RATIO 높이까지 내려왔을 때.
#   정지하면 전방카메라를 끈다. 가로선을 못 보면 EXIT_STRAIGHT_MAX_DIST 에서 멈춘다.
# False: 예전처럼 EXIT_STRAIGHT_DIST 만큼 시간으로 직진.
EXIT_STRAIGHT_CAMERA_STOP = True
EXIT_STOP_FAR_Y_RATIO = 0.90          # 화면 높이 비율. 0.90 = 아래에서 10% 선 (OUT 쪽 흰 가로선)
# 이 높이보다 아래(화면 맨 밑)에 걸린 가로선은 무시한다. 정지 기준보다 커야 한다.
EXIT_STOP_FAR_Y_MAX = 0.99
# 가로선이 정지 기준 바로 위(기준 - 이 값)까지 내려온 뒤 화면 밑으로 사라지면, 놓친 게 아니라
# 지나간 것으로 보고 정지한다 (화면 아래쪽에서는 선이 한두 프레임 만에 빠져나간다).
EXIT_STOP_PASSED_MARGIN = 0.10
EXIT_STOP_CONFIRM_FRAMES = 2          # 이 프레임 수만큼 연속으로 보여야 정지
EXIT_STOP_LINE_MIN_LEN_FRAC = 0.4     # 가로선으로 인정할 최소 길이 (화면 폭 비율)
EXIT_STOP_LINE_MIN_DEV_DEG = 75.0     # 수직에서 이 각도 이상 누워야 가로선 (수평 +-15도 이내)
EXIT_STRAIGHT_MAX_DIST = 6.0          # 가로선을 못 봤을 때의 안전 정지 거리(m)
# 후방카메라 두 선 가이드 (선 검출 설정은 전방 LANE_GUIDE_* 를 같이 쓴다)
REAR_GUIDE_ENABLED = True
# 두 선 사이 목표 위치: 0 = 영상 왼쪽 선, 0.5 = 정중앙, 1 = 영상 오른쪽 선.
# 후방 영상의 오른쪽 = 차의 왼쪽(평행주차칸 쪽)이므로, 0.5 보다 키우면 평행주차칸 쪽으로 붙는다.
REAR_GUIDE_TARGET_RATIO = 0.5
# 전진하면서 뒤를 보므로 영상 좌우가 차 좌우와 반대 -> 옆 위치 오차의 조향 부호가 전방과 반대.
# 실차에서 반대로 꺾이면 해당 부호를 뒤집는다 (LAT = 옆 위치, HEAD = 방향).
REAR_GUIDE_LAT_SIGN = -1.0
REAR_GUIDE_HEAD_SIGN = 1.0
REAR_GUIDE_STEER_LIMIT = 40
# 출차 뒤 후방 영상에서 통로와 나란한 선은 평행주차칸 윗선 하나뿐이고, 영상 오른쪽(= 차 왼쪽)에
# 보인다. 영상 왼쪽에는 수직주차칸 칸막이 선(진행 방향과 직각)뿐이라 기준으로 쓰면 안 된다
# (2026-12-02 주행: 왼쪽 선 하나만 잡고 조향 -87 로 왼쪽으로 꺾임).
#   -> 영상 오른쪽 선이 잡혔을 때만 조향하고, 방향(소실점)만 맞춘다.
# True 로 바꾸면 두 선이 모두 잡혔을 때 옆 위치(REAR_GUIDE_TARGET_RATIO)도 같이 맞춘다.
REAR_GUIDE_USE_LATERAL = False
# 후방 카메라의 지평선 높이(화면 비율). 선 하나로 방향을 계산하므로 이 값이 틀리면 차가
# 그만큼 비스듬한 방향을 "똑바로"라고 보고 유지한다 (0.1 틀리면 약 7도).
# 0.23 = 2026-12-02 주행(Log/lidar_20261202_193528)에서 통로 양쪽 선이 모두 잡힌 후방
# 프레임 21장의 두 선 교점 높이 중앙값(0.230, 대부분 0.23~0.24). 카메라 각도를 바꾸면 다시 잰다.
REAR_GUIDE_HORIZON_Y_RATIO = 0.23
REAR_GUIDE_VP_TOL_RATIO = 0.45     # 소실점 허용 폭 (화면 폭 비율)
# -----------------------------------------------------------------------------
# 평행주차 — 수직주차 출차가 정지한 자리에서 이어서 실행한다 (ctrl_zero/parking_parallel.py).
#   그 자리에 차를 직접 세워 놓고 평행주차만 돌리려면:  --mode parking_logic --parallel-only
# 시퀀스: 정지 -> 직선 후진(왼쪽 차의 앞 모서리가 정해진 위치에 올 때까지)
#         -> 정지(바퀴 좌측 미리 꺾기) -> 좌 풀락 후진으로 진입 각도까지 회전
#         -> 그 각도 그대로 직선 후진(칸 진입)
#         -> 정지(바퀴 우측으로) -> 우 풀락 후진으로 최종 각도까지 펴기
#         -> 정차 -> 들어온 순서를 거꾸로, 같은 조향·같은 PWM·같은 시간으로 전진 출차 -> 직진
#
# 곡선 길이·직선 후진 길이·시작 위치는 아래 두 "각도"와 실측값에서 자동으로 계산된다
# (parallel_parking_plan). 각도를 바꾸려면 ENTRY / FINAL 각도만 바꾸면 된다.
#
# 실측 근거 (2026-12-02 주행 기록):
#   - 좌/우 풀락 후진(PWM -150)은 2.6 m 에 약 90도 -> 회전반경 1.65 m 로 계산해야 맞는다.
#     (1.85 m 로 계산한 45도 주행은 실제 약 50도로 서고 뒷바퀴가 안쪽 선을 넘었다.)
#   - 직선 후진(PWM -80, 조향 -16)은 0.226 m/s, 방향이 +-0.5도로 유지된다.
#   - LiDAR 에 보이는 차 길이 0.66 m, 두 차 사이 1.85 m.
# 30도 직진입(2026-12-02 204433 주행): 직선 후진 중 앞차 뒷모서리가 내 차 옆면 2 cm 를 지나갔고,
#   뒤쪽은 안전 정지가 뒤차 13 cm 앞에서 세웠다 -> 30도 직진입은 이 칸에 안 맞는다.
# 45도로 들어가 22.5도로 펴기(계산, 실제가 LiDAR 보다 7 cm 씩 좁다고 보고):
#   앞차 13 cm, 뒤차 15 cm, 바퀴~선 10 cm.
# -----------------------------------------------------------------------------
PARALLEL_PARKING_ENABLED = True
# [진입 각도] 좌 풀락 후진으로 만드는 각도(도). 이 각도로 칸에 비스듬히 들어간다.
PARALLEL_ENTRY_ANGLE_DEG = 45.0
# [최종 각도] 직선 후진 뒤 우 풀락 후진으로 펴서 서는 각도(도). 0 = 통로와 나란.
#   ENTRY 와 같게 두면 펴는 단계를 건너뛴다.
PARALLEL_FINAL_ANGLE_DEG = 17.5
# 풀락 후진의 실제 회전반경(m). 주차 후 각도가 목표보다 크면(더 섰으면) 키우고, 작으면 줄인다.
PARALLEL_TURN_RADIUS_M = 1.65
# [앞뒤 위치] 두 차 사이 정가운데에서 뒤차 쪽으로 옮겨 넣는 거리(m).
#   앞차(가까운 차)에 가깝게 지나가면 키우고, 뒤차에 가까우면 줄인다(1:1).
PARALLEL_ALONG_SHIFT_M = 0.06
# [깊이] 계산된 깊이에 더하는 값(m). 바퀴가 통로 쪽 선을 밟으면 +, 안쪽 선을 밟으면 -.
PARALLEL_DEPTH_TRIM_M = 0.0
# 현장 치수 (LiDAR 기록에서 잰 값)
PARALLEL_GAP_M = 1.85                 # 앞차 뒤끝 ~ 뒤차 앞끝 (LiDAR 에 보이는 차체 기준)
PARALLEL_NEAR_CAR_VISIBLE_M = 0.66    # LiDAR 에 보이는 앞차 길이
PARALLEL_CAR_INSET_M = 0.20           # 주차된 차 옆면 ~ 칸의 통로 쪽 선
PARALLEL_BAY_DEPTH_M = 0.95           # 칸 깊이
# [옆 거리 보정] 후진하면서 잰 "내 차 중심선 ~ 왼쪽 차 옆면" 거리가 기준과 다르면
#   직선 후진 길이(더 멀면 더 길게)와 시작 위치(더 멀면 더 일찍)를 같이 고친다. 식은 각도에서 나온다.
PARALLEL_ARC_FROM_LATERAL = True
PARALLEL_LATERAL_NOMINAL_M = 1.24     # 마지막 주행(203309)을 이 방식으로 다시 잰 값
PARALLEL_STRAIGHT_ADJUST_MAX_M = 0.6
# 왼쪽 차로 볼 범위: 옆으로 0.6~1.9 m, 앞뒤로 -3.2~+0.6 m (LiDAR 기준).
PARALLEL_CAR_BAND_Y_M = (0.6, 1.9)
PARALLEL_CAR_BAND_X_M = (-3.2, 0.6)
# 이 거리만큼 후진해도 시작 위치가 안 나오면 중단하고 선다 (2번 배치는 1.5 m 더 뒤에 있다).
PARALLEL_BACK_SEARCH_MAX_M = 4.5
# 시작 위치에서 더 후진하는 미세 조정(m). 보통 0.
PARALLEL_AFTER_DETECT_M = 0.0
PARALLEL_ARC_STEER = -100          # 진입 곡선: 좌 풀락
PARALLEL_ALIGN_STEER = 100         # 펴는 곡선: 우 풀락
PARALLEL_ALIGN_PAUSE_S = 0.7       # 펴기 전에 서서 바퀴를 반대로 꺾는 시간(초)
# 직선 후진 조향 = 전진 직진과 같은 값. 조향 0 으로 후진하면 2 m 에 7.5도 돌아간다(기록 확인).
PARALLEL_BACK_STEER = PARKING_LOGIC_EXIT_STRAIGHT_STEER
PARALLEL_BACK_SPEED = -80          # 직선 후진 PWM
PARALLEL_ARC_SPEED = -150          # 좌 풀락 후진 PWM
PARALLEL_HOLD_SEC = 5.5            # 주차 후 정차 시간(초)
# 출차: 들어온 구간들을 거꾸로, 같은 조향·같은 PWM 크기(전진)·실제로 달린 시간만큼 되짚는다.
# 안전 정지로 중간에 섰으면 거기까지만 되짚는다. 아래 PWM 은 그 뒤 마지막 직진에만 쓴다.
PARALLEL_EXIT_SPEED = 150
PARALLEL_EXIT_STRAIGHT_M = 3.54    # 출차 곡선 뒤 직진 거리(m): OUT 선을 앞바퀴가 넘을 때까지 (PWM 150 에서 약 7.9초)
# [안전 정지] 진입 중 뒤~오른쪽 뒤(ROS 160~240, 뒤차 방향)에 이 거리(mm) 안으로 뭔가 잡히면
#   그 자리에서 정차한다. LiDAR 는 뒤끝에서 4 cm 안쪽이라 400 이면 차체 기준 10 cm 남짓. 0 = 끔.
PARALLEL_REAR_STOP_MM = 400.0
PARALLEL_REAR_SECTOR_ROS_DEG = (160.0, 240.0)


def parallel_parking_plan() -> dict:
    """Entry geometry for PARALLEL_ENTRY_ANGLE_DEG -> PARALLEL_FINAL_ANGLE_DEG.

    Left-lock reverse arc to the entry angle, straight reverse along it, right-lock
    reverse arc back to the final angle (all radius R).  The wheel rectangle ends
    centred in the bay depth and PARALLEL_ALONG_SHIFT_M toward the far car from the
    middle of the gap.  Metres; the trigger is in the LiDAR frame.
    """
    t1 = math.radians(min(max(PARALLEL_ENTRY_ANGLE_DEG, 10.0), 90.0))
    t2 = math.radians(min(max(PARALLEL_FINAL_ANGLE_DEG, 0.0), math.degrees(t1)))
    r = PARALLEL_TURN_RADIUS_M
    wb = PARKING_WHEELBASE_M
    lidar_behind_axle = PARKING_LIDAR_BEHIND_FRONT_M - 0.801     # LiDAR is this far behind the rear axle
    # rear-axle depth with the wheels centred between the two bay lines at the final angle
    depth = (PARALLEL_LATERAL_NOMINAL_M - PARALLEL_CAR_INSET_M
             + (PARALLEL_BAY_DEPTH_M + wb * math.sin(t2)) / 2.0 + PARALLEL_DEPTH_TRIM_M)
    arcs_depth = r * (1.0 + math.cos(t2) - 2.0 * math.cos(t1))
    straight_m = max(0.0, (depth - arcs_depth) / math.sin(t1))
    travel = r * (2.0 * math.sin(t1) - math.sin(t2)) + straight_m * math.cos(t1)
    # rear axle at the end, measured from the near car's (visible) front corner
    axle_end = -(PARALLEL_NEAR_CAR_VISIBLE_M + PARALLEL_GAP_M / 2.0 + wb * math.cos(t2) / 2.0
                 + PARALLEL_ALONG_SHIFT_M)
    corner_x = -(axle_end + travel) + lidar_behind_axle        # corner in the LiDAR frame at the arc start
    return {
        "entry_deg": math.degrees(t1),
        "final_deg": math.degrees(t2),
        "arc_m": r * t1,
        "straight_m": straight_m,
        "align_m": r * (t1 - t2),
        "straight_gain": 1.0 / math.sin(t1),                  # per metre of extra lateral
        "corner_x_m": corner_x,
        "corner_gain": math.cos(t1) / math.sin(t1),           # start this much earlier per metre of extra lateral
    }

# 수직주차 모드에서 카메라를 여는 영상 형식. 기본 형식(YUY2)으로는 전방·후방 C920 을
# 동시에 열 수 없고(두 번째가 실패), MJPG 로 열면 둘 다 30 fps 로 동작한다.
PARKING_CAMERA_FOURCC = "MJPG"
# 출차가 끝난 뒤 동작. False(기본) = 그 자리에서 정지.
# True = 일반 주행(--mode auto 차선 주행, PWM 230~255)으로 넘어간다 -> 출차 직후 급가속하므로 끔.
EXIT_RESUME_AUTO = False

# Camera
# 이 PC(dshow) 기준(11/25 확인): 0=전방 C920, 1=노트북 내장, 2=후방 C920, 3=Windows 가상 카메라.
# USB를 다른 포트에 꽂거나 재부팅하면 번호가 바뀔 수 있다 -> scripts/preview_cameras.py로 재확인.
CAMERA_INDEX = 0
CAMERA_BACKEND = "dshow" if IS_WINDOWS else "any"  # Windows: "dshow" 권장(필요 시 "msmf"). Linux: "any"(V4L2).
CAMERA_WIDTH = 0
CAMERA_HEIGHT = 0
CAMERA_FPS = 0

# Arduino / motor
USE_ARDUINO = True
ARDUINO_PORT = "COM5" if IS_WINDOWS else "auto"  # Linux: 자동 탐지 (보통 /dev/ttyACM0)
ARDUINO_BAUDRATE = 115200
DRIVE_MAX_PWM = 255

# LiDAR
USE_LIDAR = True
LIDAR_PORT = "COM6" if IS_WINDOWS else "/dev/ttyUSB0"  # 이 PC: CP2102(Silicon Labs) = COM6
LIDAR_POLL_EVERY_N_FRAMES = 1
LIDAR_STOP_DISTANCE_MM = 450.0
LIDAR_SLOW_DISTANCE_MM = 900.0
LIDAR_MIN_SPEED_SCALE = 1.0

# Timed obstacle mode: shift to the opposite lane for a fixed time, then hand
# control straight back to normal lane following (no counter-steer pass phase).
OBSTACLE_MISSION_ENABLED = True
LIDAR_RAW_ANGLE_FOR_ROS_ZERO_DEG = 180.0

OBSTACLE_DISTANCE_MM = 2000.0
OBSTACLE_TRIGGER_FRAMES = 2
# Choose the avoidance proximity source with USE_LIDAR:
#   True  -> LiDAR front sector (OBSTACLE_LIDAR_* / OBSTACLE_DISTANCE_MM)
#   False -> camera only, using the car bbox bottom edge (far_y).  Trigger once
#            far_y / frame_height >= this ratio.  A closer car sits lower in the
#            frame, so RAISE it to react only when nearer, LOWER it to react
#            farther, 0.0 = any central car triggers.  Watch the [OBS] log's
#            far_y= value to tune it to your camera geometry.
OBSTACLE_CAMERA_TRIGGER_FAR_Y_RATIO = 0.4

OBSTACLE_LANE2_SHIFT_STEER = -60
OBSTACLE_LANE1_SHIFT_STEER = 60
OBSTACLE_SHIFT_OUT_SECONDS = 3
# Extra shift-out time per unit of steering at detection (seconds per steer unit).
# duration = OBSTACLE_SHIFT_OUT_SECONDS + |steer_at_detection| * this. 0 disables.
OBSTACLE_SHIFT_OUT_STEER_WEIGHT = 0.000
OBSTACLE_RETRIGGER_COOLDOWN_SECONDS = 2
# obstacle_automatic: True -> end the shift-out when the target lane's look-ahead
# point is centred (S-curve safe), then lock lane following onto that lane.
# False -> the original timed shift-out above.
OBSTACLE_AUTOMATIC = True
OBSTACLE_AUTO_LOOKAHEAD_RATIO = 0.30      # 0 = near point, 1 = far point
OBSTACLE_AUTO_CENTER_TOLERANCE = 0.2     # |x_err| / frame_centre_x
OBSTACLE_AUTO_SETTLE_FRAMES = 2
OBSTACLE_AUTO_MIN_SHIFT_SECONDS = 0.30
OBSTACLE_AUTO_MAX_SHIFT_SECONDS = 2.50
OBSTACLE_AUTO_LANE_LOCK_SECONDS = 1.50
# Single source of truth for the front LiDAR sector, in ROS angles (forward=0,
# left=+, right=-).  Drives BOTH the obstacle-avoidance trigger AND the UI/log
# nearest-range display, so the number on screen always matches the wedge the
# trigger looks at.  ROS = LIDAR_RAW_ANGLE_FOR_ROS_ZERO_DEG - raw_angle.
OBSTACLE_LIDAR_MIN_ROS_DEG = -20.0
OBSTACLE_LIDAR_MAX_ROS_DEG = 20.0
# Print the full per-frame obstacle diagnostic (phase, lane, every gate, trigger
# reason, far_y value) to the console.  Set False to only log detect/clear.
OBSTACLE_LOG_EVERY_FRAME = False

# --mode parking_sim / parking_logic 공통: LiDAR 장착 ---------------------------
# LiDAR는 지금 **뒷범퍼**에 달려 있고 센서 정면이 차 뒤쪽을 향한다(앞범퍼용과
# 180도 반대로 장착). 그래서 주차에서는 원시각 0도를 차량 정면으로 본다:
#   ROS 각도 = (PARKING_LIDAR_RAW_ANGLE_FOR_ROS_ZERO_DEG - raw) mod 360
#   정면=0, 왼쪽=+90, 오른쪽=-90(=270), 뒤=180.
# (주행 모드 장애물 감지용 LIDAR_RAW_ANGLE_FOR_ROS_ZERO_DEG 와는 별개 값.)
# 앞범퍼로 다시 옮기면 180.0 으로 되돌리고 PARKING_LIDAR_BEHIND_FRONT_M = 0.0.
PARKING_LIDAR_RAW_ANGLE_FOR_ROS_ZERO_DEG = 0.0
# 앞범퍼 -> LiDAR 거리(m). 앞범퍼~뒷범퍼 = 0.95 m.
# 기존 주차 시간 파라미터는 앞범퍼 LiDAR 기준으로 맞춰져 있었으므로, 이 거리만큼
# 늦게 감지되는 것을 아래 속도 추정값으로 시간 보정한다(빌드 함수에서 자동 계산).
PARKING_LIDAR_BEHIND_FRONT_M = 0.95
# 이 거리(mm)보다 가까운 LiDAR 점은 무시한다(어댑터·자기 차체 반사 제거).
# 뒷범퍼에서는 옆 차량까지 최소 약 0.5 m 이상이라 350 mm 컷은 안전하다.
PARKING_LIDAR_MIN_VALID_MM = 350.0
# PWM -> 속도(m/s) 추정: 데드밴드 8, PWM 255 = 0.778 m/s 선형(sim/config 실측 기반).
# 실제 차가 더 빠르면 값을 키우고, 느리면 줄인다(위치 보정 시간에만 쓰임).
PARKING_SPEED_MPS_AT_255 = 0.778
PARKING_PWM_DEADBAND = 8

## LiDAR 주행 기록 (--lidar-record, --drive-only) -----------------------------
# 출발해서 끝까지 가면서 LiDAR 원시 측정값·스캔·직선(도형)·차량 앞면 후보를
# Log/lidar_<시각>/ 에 남긴다. 다시 분석: python scripts/lidar_replay.py Log/lidar_<시각>
# 차량 앞면(통로 쪽 면) 후보를 찾는 범위: 오른쪽 정측면 앞 5도 ~ 뒤로 75도
# (뒷범퍼 LiDAR, raw0=0 기준 raw 85~165도). 정지점에서 이웃 차들은 뒤로 29~68도에 있다.
PARKING_RECORD_FACE_SECTOR_ROS_DEG = (195.0, 275.0)
PARKING_RECORD_FACE_LEN_M = (0.42, 0.75)   # 차 폭 0.55 m 기준, 앞면으로 인정할 선 길이
PARKING_RECORD_FACE_MAX_TILT_DEG = 20.0    # 진행 방향과 이 각도 이내로 평행해야 앞면
PARKING_RECORD_PNG_EVERY = 1
# --parallel-test: 수직주차를 평소대로 하고, 출차를 시작하는 순간부터 LiDAR 를 기록한다.
# 평행주차 구역은 출차 후 차 왼쪽에 있으므로 왼쪽 차량 옆면(길이 0.99 m)을 후보로 표시한다.
# 범위: 왼쪽 정측면 앞 5도 ~ 뒤로 75도 (ROS 85~165, 뒷범퍼 LiDAR raw0=0 기준 raw 195~275).
PARKING_PARALLEL_TEST_FACE_SECTOR_ROS_DEG = (85.0, 165.0)
PARKING_PARALLEL_TEST_FACE_LEN_M = (0.60, 1.20)               # 스캔 N개마다 탑다운 PNG 저장 (0 = 저장 안 함)
# --drive-only: 주차하지 않고 탐색 직진(같은 속도·같은 카메라 가이드)만 하다가
# 이 시간(초)이 지나면 멈춘다. 그 전에 멈추려면 스페이스, 끝내고 저장하려면 q.
PARKING_DRIVE_ONLY_MAX_S = 30.0

# 첫 번째 주차 차량을 확인하는 오른쪽 측면 각도 범위.
PARKING_SEARCH_SECTOR_ROS_DEG = (270.0, 275.0)
# 수직주차(parking_logic) 첫 차 감지 범위: 오른쪽 정측면(90도) ~ 뒤로 30도(120도).
# ROS 240~270 = 뒷범퍼 LiDAR(raw0=0) 기준 raw 90~120. (parking_sim 은 위 값을 그대로 씀)
PARKING_LOGIC_SEARCH_SECTOR_ROS_DEG = (240.0, 270.0)
# 후진 중 왼쪽 주차 차량과의 거리를 확인하는 각도 범위 (min<max 폭이 있어야 함!).
PARKING_LEFT_SECTOR_ROS_DEG = (70.0, 90.0)
# 후진 중 오른쪽 주차 차량과의 거리를 확인하는 각도 범위 (min<max 폭이 있어야 함!).
PARKING_RIGHT_SECTOR_ROS_DEG = (270.0, 290.0)

# 탐색 범위의 평균 거리가 이 값(mm) 이하면 첫 번째 차량을 감지한 것으로 판단한다.
PARKING_SEARCH_DETECT_MM = 2500.0
# 직선 후진 중 좌우 평균 거리가 모두 이 값(mm) 이하면 정상 주차 완료로 판단한다.
PARKING_SIDE_DETECT_MM = 1500.0

# 직진에 사용하는 조향 명령값
PARKING_STRAIGHT_STEER = 0
# 첫 차량 탐색, 접근, 출차에 사용하는 전진 PWM 속도.
PARKING_SEARCH_SPEED = 150
# 우측 곡선 후진(ARC_BACK)에 사용하는 후진 PWM 속도.
PARKING_REVERSE_STRAIGHT_SPEED = -150
# 직선 후진(STRAIGHT_BACK)에 사용하는 후진 PWM 속도 (곡선 후진과 별도, 음수=후진).
# 주의: 펌웨어 DRIVE_DEADBAND_PWM=8 이라 |값|이 8 이하면 안 움직인다.
PARKING_SIM_STRAIGHT_BACK_SPEED = -30
# 뒷범퍼 LiDAR: 좌우 차량을 처음 본 뒤(차 뒷부분만 베이에 들어간 시점) 차 길이만큼
# 더 직선 후진할 때의 PWM. -30은 너무 느려 추가 후진이 ~14초가 되므로 별도 값.
PARKING_SIM_SIDE_EXTRA_BACK_SPEED = -70

# 첫 번째 차량의 뒤쪽 끝이 탐색 범위에서 사라진 뒤 직진하는 시간(초).
# 늘리면 전진 스윙을 더 앞쪽에서 시작하고, 줄이면 더 뒤쪽에서 시작한다.
PARKING_SIM_APPROACH_S = 3.8
# 왼쪽 최대 조향으로 전진하여 차 앞부분을 주차 공간 반대쪽으로 벌리는 시간(초).
PARKING_SIM_SWING_S = 1.70
# 오른쪽 최대 조향으로 후진하여 차체를 주차 공간 안으로 회전시키는 시간(초).
PARKING_SIM_ARC_S = 5.0
# 전진 스윙 후 정지한 채 바퀴를 오른쪽으로 미리 돌려 놓는 시간(초).
PARKING_SIM_GEAR_PAUSE_SECONDS = 1.0
# 좌우 차량 감지에 실패했을 때 직선 후진을 강제로 끝내는 최대 시간(초).
# 이 타임아웃이 발생하면 자동 출차하지 않고 정지 상태를 유지한다.
PARKING_SIM_STRAIGHT_BACK_MAX_SECONDS = 10.0

## 출차
# 출차 시작 전 정지 시간(초).
PARKING_SIM_PARKED_PAUSE_S = 4.0
# 조향 0으로 직진 출차하는 시간(초).
PARKING_SIM_EXIT_APPROACH_S = 2.0
# 우측 조향을 유지하며 곡선 전진 출차하는 시간(초).
PARKING_SIM_EXIT_ARC_S = 7.5

# 전진 스윙 단계의 조향값: -100은 왼쪽 최대 조향.
PARKING_SIM_SWING_STEER = -100
# 곡선 후진 단계의 조향값: +100은 오른쪽 최대 조향.
PARKING_SIM_ARC_STEER = 100
# 곡선 전진 출차 단계의 조향값: +100은 오른쪽 최대 조향.
PARKING_SIM_EXIT_ARC_STEER = 100

# 주차 및 출차 상태 머신에 전달할 전진 속도.
PARKING_SIM_FORWARD_SPEED = PARKING_SEARCH_SPEED
# 주차 상태 머신에 전달할 후진 속도.
PARKING_SIM_REVERSE_SPEED = PARKING_REVERSE_STRAIGHT_SPEED

# 첫 차량이 연속으로 감지되어야 하는 최소 시간(초). 0이면 즉시 인정한다.
PARKING_SIM_DETECT_HOLD_SECONDS = 0.0
# 첫 차량의 미감지 상태가 유지되어야 하는 최소 시간(초).
# 0이면 한 번의 미감지로 즉시 차량의 뒤쪽 끝을 통과했다고 판단한다.
PARKING_SIM_CLEAR_HOLD_SECONDS = 0.0
# 직선 후진 중 좌우 차량이 모두 가까운 상태로 유지되어야 하는 최소 시간(초).
# 0이면 한 번의 측정만으로 정상 주차 완료를 판단한다.
PARKING_SIM_SIDE_HOLD_SECONDS = 0.0
# 출발('t') 직후 이 시간(초) 동안은 LiDAR 차량 감지를 무시하고 직진만 한다.
# 출발 위치 옆의 벽·사람을 첫 번째 차로 오인하는 것을 막는다. 0이면 끔.
PARKING_SIM_SEARCH_IGNORE_S = 1.5

## 첫 직진(SEARCH/APPROACH) 카메라 헤딩 가이드 — 모델 기반.
# 왼쪽 ROI만 남기고(나머지 검게), horizontal 흰 선을 모델 추론 전에 지운 뒤,
# 기존 YOLO 차선 모델을 돌려 나온 driving area의 heading/offset으로 조향한다.
# (전처리는 parking_logic과 동일한 ctrl_zero/vision/parking_line.py를 공유)
PARKING_SIM_USE_CAMERA_GUIDE = True
PARKING_GUIDE_ROI_LEFT_RATIO = 0.5        # 왼쪽에서 이 비율만큼만 모델에 보임
PARKING_GUIDE_ROI_TOP_RATIO = 0.20        # 위쪽 이 비율은 잘라냄(원경/천장)
# 전방캠은 원근 때문에 차선이 이미지상 많이 기울어 보임 -> 가이드 전용 각도 임계.
# (parking_logic 후방캠의 PARKING_LINE_*와 별개)
PARKING_GUIDE_VERTICAL_MAX_DEV_DEG = 75.0   # 수직에서 이 이내면 차선 대시로 유지+연장
PARKING_GUIDE_HORIZONTAL_MIN_DEV_DEG = 85.0 # 이 이상만 horizontal로 보고 지움
# 조향 = 소실점(VP) 홀드. 두 선이 실제 평행이면, 차가 그 선들과 평행한 순간
# 두 선의 이미지 교점(소실점)이 화면 중앙 x에 온다 — 측방 위치와 무관, 요(yaw)만
# 반영되는 불변량이라 기준값 캘리브레이션이 필요 없다.
#   steer = VP_GAIN * (vp_x - cx) / cx
PARKING_GUIDE_VP_GAIN = 60.0              # 반대로 꺾이면 부호 반전
PARKING_GUIDE_STEER_LIMIT = 60            # 가이드 조향 클램프

## 첫 직진 가이드 방식 선택 (parking_sim, parking_logic 공통)
#   "lane_pair" : 차 왼쪽 선 1개 + 오른쪽 선 1개 -> 두 선의 가운데를 따라 직진 (기본)
#                 횡방향 오차 + 소실점 각도 오차. BEV 보정 필요 없음 (ctrl_zero/vision/lane_pair_guide.py)
#   "right_line": 오른쪽 선 1개 + 주차칸 폭/2 오프셋 (BEV 4점 보정 필요, 아래 RIGHT_GUIDE_*)
#   "left_vp"   : 예전 왼쪽 ROI 2선 소실점 방식 (위 PARKING_GUIDE_*, PARKING_LOGIC_GUIDE_* 설정).
# right_line 은 BEV 4점이 바닥 밖(수평선 위)으로 잡혀 횡오차가 틀렸고, 오른쪽은 주차된 흰 차
# 차체 모서리를 선으로 잡았다 -> 양쪽 선을 하나씩 잡는 lane_pair 로 교체.
PARKING_GUIDE_METHOD = "lane_pair"

## lane_pair 설정 (이미지 비율/픽셀 기준)
# 바닥만 보도록 이 높이 비율 위쪽은 버린다. 실제 화면에서 바닥 끝은 ~0.43, 멀리 있는 오른쪽 선은
# 0.50~0.75 에 보이므로 0.45 (예전 0.50 은 왼쪽 열 출발 때 오른쪽 선 대부분을 잘랐다).
LANE_GUIDE_ROI_TOP_RATIO = 0.45
# 흰 선 검출: 절대 밝기(이상) 또는 주변 바닥보다 TOPHAT 만큼 밝으면 선. 얇고 흐린 선도 잡는다.
LANE_GUIDE_WHITE_THRESH = 180
LANE_GUIDE_TOPHAT_THRESH = 22             # 0 = 끔. 오른쪽 먼 선은 바닥보다 ~30 밝음 (예전 35 로는 탈락)
LANE_GUIDE_HOUGH_THRESHOLD = 40
LANE_GUIDE_MIN_LINE_FRAC = 0.08           # 선 조각 최소 길이 = ROI 높이 비율
# 차선 기울기(수직 기준 도). 이 범위 밖(가로 주차선, 세로 기둥/차 옆면)은 버린다.
LANE_GUIDE_MIN_LEAN_DEG = 8.0
LANE_GUIDE_MAX_LEAN_DEG = 72.0
# 차량 중심이 화면 x 어디인지 (카메라가 차 가운데면 0.5)
LANE_GUIDE_CAR_CENTER_X_RATIO = 0.5
# 소실점 필터: 진행 방향과 평행한 선은 모두 지평선 위 소실점을 지난다. 그 근처(±TOL x 화면폭)를
# 지나지 않는 선(가로 주차선, 주차된 차 윤곽, 사람, 매트 주름)은 버린다.
# 지평선 높이는 두 선이 같이 보이면 자동으로 학습되고, 이 값은 시작값 (보내 준 화면 기준 ~0.33).
LANE_GUIDE_HORIZON_Y_RATIO = 0.33
LANE_GUIDE_VP_TOL_RATIO = 0.30
# 옆 위치 목표:
#   "hold_left": 출발('t') 순간의 왼쪽 선과의 거리를 그대로 유지하며 직진 (기본).
#                왼쪽 선은 출발점 4곳 모두에서 가깝고 잘 보이고, 수직주차 계획(정지점 거리,
#                LiDAR 측면거리로 정하는 직선 후진)은 각 출발점에서 똑바로 직진하는 걸 전제로
#                8경우(출발점 4 x 장애물 2) 검증돼 있다.
#   "center"   : 두 선 사이 TARGET_RATIO 위치 (0 = 왼쪽 선, 0.5 = 정중앙, 1 = 오른쪽 선).
#                오른쪽 선이 안 보이면 방향만 유지.
LANE_GUIDE_LATERAL_MODE = "center"
LANE_GUIDE_TARGET_RATIO = 0.5
# 조향 = SIGN * (K_LAT * 횡오차 + K_HEAD * 소실점오차 + K_LAT_D * 횡오차 변화율), 오차는 화면 반폭으로 정규화.
# parking_logic 은 여기에 PARKING_LOGIC_SEARCH_STEER(트림)를 더한다. 반대로 꺾이면 SIGN = -1.
LANE_GUIDE_K_LAT = 120.0                  # 시뮬레이션: 60 -> 조향 쏠림 6 에서 13 cm 밀림, 120 -> 9 cm
LANE_GUIDE_K_HEAD = 50.0                  # 예전 VP 가이드 게인과 같은 의미
LANE_GUIDE_K_LAT_D = 0.0
LANE_GUIDE_STEER_SIGN = 1.0
LANE_GUIDE_STEER_LIMIT = 60
LANE_GUIDE_EMA_ALPHA = 0.4                # 지수평활 (1 = 필터 없음)
LANE_GUIDE_HOLD_S = 0.5                   # 한쪽 선을 놓쳐도 이 시간까지 마지막 선 유지
# 한쪽 선만 남았을 때의 조향 (첫 직진):
#   "hold"   : 두 선이 다 보이던 마지막 구간의 조향(중앙값)을 그대로 유지한다.
#              남은 한 선으로는 조향하지 않는다. 두 선이 다시 보이면 원래대로 따라간다.
#   "heading": 남은 한 선의 방향(소실점)만 맞춘다. 옆 위치는 건드리지 않는다.
#   "width"  : 예전 동작. 기억해 둔 차선 폭으로 가운데를 추정해 계속 따라간다
#              (기억한 폭이 틀리면 남은 선 쪽으로 꺾인다).
LANE_GUIDE_ONE_LINE_MODE = "hold"
LANE_GUIDE_ONE_LINE_HOLD_WINDOW_S = 1.0   # "hold": 이 시간 동안의 두 선 조향 중앙값을 유지값으로 쓴다
# (center 모드) 한쪽만 보이면 두 선이 같이 보였을 때 기억한 차선 폭으로 목표를 추정한다.
# 한 번도 같이 못 봤으면 임의 폭을 쓰지 않고 방향(소실점)만 유지한다.
LANE_GUIDE_DEFAULT_WIDTH_RATIO = 0.9      # (사용 안 함, 호환용)
LANE_GUIDE_LOST_TIMEOUT_S = 1.0           # 두 선 모두 이 시간 넘게 없으면 아래 RIGHT_GUIDE_LOST_ACTION
# 주차칸 폭 (m, 선 중심~선 중심). 규정 주차 피치 950 mm (위 수직주차 블록은 0.94 m 사용).
PARKING_SLOT_WIDTH = 0.95
# 오른쪽 선 검출 ROI (이미지 비율): x >= LEFT 비율, y >= TOP 비율 인 영역만 본다.
RIGHT_GUIDE_ROI_LEFT_RATIO = 0.5
RIGHT_GUIDE_ROI_TOP_RATIO = 0.20
# 선 검출 기준 (어두우면 WHITE_THRESH 낮춤, 잡음이 많으면 HOUGH_THRESHOLD 높임)
RIGHT_GUIDE_WHITE_THRESH = 180
RIGHT_GUIDE_HOUGH_THRESHOLD = 50
RIGHT_GUIDE_MIN_LINE_FRAC = 0.12
# 진행 방향과 평행하다고 볼 최대 각도 (BEV 에서 수직 기준, 도)
RIGHT_GUIDE_MAX_ANGLE_DEG = 25.0
# 버드아이뷰: 바닥에서 "직사각형"을 이루는 4점 (이미지 비율, 좌하/우하/우상/좌상)과
# 그 직사각형 아래 변(좌하~우하)의 실제 길이(m). 바닥에 테이프로 직사각형을 붙여 맞춘다.
# 원근 때문에 픽셀 오프셋은 깊이마다 달라지므로 BEV 에서 m 단위로 오프셋을 준다.
RIGHT_GUIDE_BEV_ENABLED = True
RIGHT_GUIDE_BEV_SRC_BOTTOM_LEFT = (0.10, 0.98)
RIGHT_GUIDE_BEV_SRC_BOTTOM_RIGHT = (0.90, 0.98)
RIGHT_GUIDE_BEV_SRC_TOP_RIGHT = (0.62, 0.35)
RIGHT_GUIDE_BEV_SRC_TOP_LEFT = (0.38, 0.35)
RIGHT_GUIDE_BEV_GROUND_WIDTH_M = 1.0
# 카메라가 차량 중심선에서 오른쪽으로 떨어진 거리(m). 가운데 달려 있으면 0.
RIGHT_GUIDE_CAR_CENTER_OFFSET_M = 0.0
# 오차를 재는 위치: 0 = 차 바로 앞(BEV 맨 아래), 1 = BEV 맨 위(멀리)
RIGHT_GUIDE_LOOKAHEAD_RATIO = 0.0
# 조향 = SIGN * (K_LAT * 횡오차[m] + K_HEAD * 각도오차[deg] + K_LAT_D * 횡오차 변화율[m/s])
# 반대로 꺾이면 SIGN 을 -1 로. parking_logic 은 여기에 PARKING_LOGIC_SEARCH_STEER(트림)를 더한다.
RIGHT_GUIDE_K_LAT = 120.0
RIGHT_GUIDE_K_HEAD = 1.5
RIGHT_GUIDE_K_LAT_D = 0.0
RIGHT_GUIDE_STEER_SIGN = 1.0
RIGHT_GUIDE_STEER_LIMIT = 60
# 지수평활 계수 (1 = 필터 없음, 작을수록 부드럽지만 늦게 반응)
RIGHT_GUIDE_EMA_ALPHA = 0.4
# 선이 안 보여도 이 시간(초)까지는 마지막 중앙선 유지, 넘으면 아래 동작
RIGHT_GUIDE_LOST_TIMEOUT_S = 1.0
RIGHT_GUIDE_LOST_ACTION = "slow"          # "slow" = 감속, "stop" = 정지 (lane_pair 도 사용)
RIGHT_GUIDE_LOST_SPEED_SCALE = 0.5        # slow 일 때 속도 배율
# 디버그 창에 검출한 선(초록), 목표 중앙선(보라), 차량 중심(하늘색)을 그린다 (lane_pair 도 사용).
RIGHT_GUIDE_DEBUG_DRAW = True


# --mode parking_logic: 기타 설정 (시퀀스 튜닝 상수는 파일 맨 위 "수직주차" 블록) ----
PARKING_LOGIC_REAR_CAMERA_INDEX = 2      # 후방 카메라 인덱스 (모니터링 화면용)
# 처음 직진(SEARCH + 첫 차 감지 후 직진) 조향 보정값. 음수=왼쪽, 양수=오른쪽.
# 오른쪽으로 치우치면 음수로(-3, -5 ...), 왼쪽으로 치우치면 양수로.
# 가이드가 켜져  가이드 조향에 이 값을 더한다(--no-guide면 이 값으로만 직진).
# 후진·출차 직진(PARKING_STRAIGHT_STEER)에는 영향 없음.
PARKING_LOGIC_SEARCH_STEER = -27


# 출발('t') 직후 이 시간(초) 동안은 LiDAR 첫 차 감지를 무시하고 직진만 한다.
# 출발 위치 옆의 벽·사람을 첫 번째 차로 오인하는 것을 막는다. 0이면 끔.
PARKING_LOGIC_SEARCH_IGNORE_S = 1.5
# 아래 후방캠 주차선 추종 설정들은 이전 시퀀스(LINE_FOLLOW) 용이다. 현재 시퀀스에는
# LINE_FOLLOW 상태가 없어(parking_logic.in_line_follow 항상 False) 실행되지 않는다.
# 직선 후진은 조향 PARKING_STRAIGHT_STEER(0) 오픈루프. 화면 파이프라인 코드가 참조해 남겨 둔다.
# 주차선 추종 조향 = sign * (heading_gain*heading_deg + offset_gain*offset_norm)
# 후진이라 조향 부호가 반대일 수 있음: 반대로 꺾이면 SIGN을 +1로.
PARKING_LOGIC_REVERSE_STEER_SIGN = -1
PARKING_LOGIC_HEADING_GAIN = 1.7
PARKING_LOGIC_OFFSET_GAIN = 40.0
PARKING_LOGIC_STEER_LIMIT = 80
# True면 후진 구간(ARC_BACK / STRAIGHT_BACK, 예전 LINE_FOLLOW 포함) 매 프레임
# 상태·경과시간·최종 steer/speed(LINE_FOLLOW면 heading_deg, offset_norm도)를 출력한다.
PARKING_LOGIC_LOG_FOLLOW = False
# SEARCH 직진 구간의 소실점(VP) 가이드 — 전방캠 사용(parking_sim과 동일 기하).
PARKING_LOGIC_GUIDE_VP_GAIN = 50.0
PARKING_LOGIC_GUIDE_STEER_LIMIT = 60
# 가이드를 첫 차 감지 후 정지점까지 직진(FORWARD_AFTER_DETECT)에도 유지.
# True = 탐색 직진 + 감지 후 직진 모두 가이드 / False = 예전처럼 탐색 직진(SEARCH)에서만.
PARKING_LOGIC_GUIDE_IN_FORWARD = True
# parking_logic 전방 가이드 전용 선 검출 기준(후방캠용 PARKING_LINE_*보다 완화).
# 후방캠 기준(최소 길이 ROI 높이의 35% ~134px, Hough 120)으로는 점선/짧게 보이는 차선이
# 자주 버려져 두 선이 잡혔다 안 잡혔다 했다. parking_sim 가이드에는 영향 없음.
PARKING_LOGIC_GUIDE_WHITE_THRESH = 180      # 흰 선 밝기 임계(선이 어두우면 낮춤, 바닥까지 잡히면 높임)
PARKING_LOGIC_GUIDE_HOUGH_THRESHOLD = 50    # 직선 인정 기준(낮을수록 잘 잡히지만 잡음도 늘어남)
PARKING_LOGIC_GUIDE_MIN_LINE_FRAC = 0.12    # 선 조각 최소 길이 = 보는 영역 높이 비율
PARKING_LOGIC_GUIDE_MAX_GAP_PX = 40         # 끊긴 조각을 한 선으로 이어 줄 최대 간격(px)
# 두 선을 잠깐 놓쳤을 때 마지막 가이드 조향을 유지하는 시간(초). 그보다 오래 못 잡으면
# PARKING_LOGIC_SEARCH_STEER로 직진. 0이면 유지하지 않음(예전 동작).
PARKING_LOGIC_GUIDE_HOLD_S = 0.5
# 후진 정지 보강: 후방캠에서 흰색 horizontal line(주차 베이 끝선)의 far_y 비율이
# 이 값 이상이면 정지한다. 라이다 측면 감지만으로는 차선이 시야에서 사라진 뒤
# 헤딩 제어가 망가지므로, 이쪽이 더 직접적인 신호다.
PARKING_LOGIC_STOP_FAR_Y_RATIO = 0.8
# 정지 로직 단계적 무장(arming). 후진 초반에는 프레임 아래쪽에 걸리는 엉뚱한 흰 선
# 때문에 far_y가 즉시 올라가 정지해 버린다. 그래서 오픈루프가 끝난 뒤 처음
# 이 횟수만큼의 "실제로 파이프라인이 돈 프레임" 동안은 far_y 컷과 정지 임계를
# 0으로 두어 정지 로직을 끄고, 그 뒤 계단식으로 원래 값(0.9/0.8)에 복귀한다.
# 벽시계가 아니라 프레임 수 기준이라 첫 프레임의 모델 로딩 멈춤(수 초)에도
# 예산이 소모되지 않는다. ~10fps 기준 35프레임 ≈ 3.5초.
PARKING_LOGIC_STOP_ARM_FRAMES = 25

# --best-model: 슬롯 모델(bbox)로 탐색 범위를 잡고, 세로선을 프레임 전체로 연장한
# 합성 프레임을 기존 차선 모델에 입력해 후진을 제어한다. keypoint는 쓰지 않는다.
PARKING_LOGIC_BEST_MODEL_PATH = BASE_DIR / "models" / "yolo" / "parking_v2_openvino_model"
PARKING_LOGIC_BEST_CONF = 0.4
# 슬롯 bbox 미검출 프레임: 직전 bbox를 중심 고정한 채 이 배율로 키워서 사용한다.
# 주차선 전처리 (ctrl_zero/vision/parking_line.py):
# ① horizontal 흰 선은 모델 추론 전에 지우고(검게), ② 끊긴 세로 대시는 연장해
# 이어 그린 뒤, 그 프레임으로 기존 YOLO 모델을 돌린다.
PARKING_LINE_ROI_TOP_RATIO = 0.1         # 프레임 위쪽 이 비율은 잘라냄(검게)
PARKING_LINE_WHITE_THRESH = 180           # 흰 선 밝기 임계
PARKING_LINE_HOUGH_THRESHOLD = 120
PARKING_LINE_MIN_LINE_FRAC = 0.35         # 대시 최소 길이 = ROI 높이 비율
PARKING_LINE_MAX_GAP_PX = 40
PARKING_LINE_VERTICAL_MAX_DEV_DEG = 45.0  # 수직에서 이 이내 = 주차선 대시(유지+연장)
# 같은 물리적 주차선의 대시들을 하나로 묶는 기준: ROI 바닥 교차점 x와 각도가 이내면 동일선.
PARKING_LINE_MERGE_X_TOL_PX = 40
PARKING_LINE_MERGE_ANGLE_TOL_DEG = 8.0
# 증거(대시 총 길이)가 강한 상위 N개 클러스터만 연장해 그림. 베이 좌우 2줄 = 2.
PARKING_LINE_MAX_LINES = 2
PARKING_LINE_HORIZONTAL_MIN_DEV_DEG = 60.0  # 수직에서 이 이상 = horizontal(지움)
# 이 높이 비율보다 아래(화면 맨 끝쪽)의 horizontal은 far_y로 인정하지 않는다.
# 후방 시야 맨 아래는 베이 끝선이 아니라 바닥 마감선/매트 경계라 far_y=1.00으로
# 즉시 정지시켜 버렸다. 따라서 far_y는 이 값을 넘을 수 없다.
PARKING_LINE_HORIZONTAL_MAX_Y_RATIO = 0.9
# 베이 끝선으로 인정할 가로선의 최소 길이(프레임 폭 대비 비율).
# 바닥의 옅은 얼룩이 짧은 "가로선"으로 잡혀 far_y를 띄우는 것을 막는다.
PARKING_LINE_HORIZONTAL_MIN_LEN_FRAC = 0.5
PARKING_LINE_EXTEND_THICKNESS_PX = 7
PARKING_LINE_ERASE_THICKNESS_PX = 15      # horizontal 지울 때 붓 두께


def parking_pwm_to_mps(pwm: int) -> float:
    """Estimated ground speed (m/s) for a drive PWM (linear, deadband aware)."""
    mag = abs(int(pwm)) - PARKING_PWM_DEADBAND
    if mag <= 0:
        return 0.0
    return mag / (255.0 - PARKING_PWM_DEADBAND) * PARKING_SPEED_MPS_AT_255


def parking_mount_shift_s(pwm: int) -> float:
    """Seconds needed at ``pwm`` to cover the front-bumper -> LiDAR distance."""
    v = parking_pwm_to_mps(pwm)
    return PARKING_LIDAR_BEHIND_FRONT_M / v if v > 0.0 else 0.0


def parking_logic_plan() -> dict:
    """Convert the vertical-parking distance constants into phase times.

    Turning radius R = wheelbase / tan(max_steer * |arc_steer|/100); the reverse
    arc turns theta = ARC_BACK_M / R and moves the rear axle R(1-cos theta) toward
    the bays (used to size the LiDAR-based straight reverse).
    """
    v_fwd = parking_pwm_to_mps(PARKING_LOGIC_FORWARD_AFTER_DETECT_SPEED)
    v_arc = parking_pwm_to_mps(PARKING_LOGIC_ARC_SPEED)
    v_sb = parking_pwm_to_mps(PARKING_LOGIC_STRAIGHT_BACK_SPEED)
    v_exit = parking_pwm_to_mps(EXIT_SPEED)
    steer_rad = math.radians(PARKING_MAX_STEER_DEG * min(abs(PARKING_LOGIC_ARC_STEER), 100) / 100.0)
    radius = PARKING_WHEELBASE_M / math.tan(steer_rad) if steer_rad > 0 else float("inf")
    theta = PARKING_LOGIC_ARC_BACK_M / radius
    return {
        "forward_after_detect_s": PARKING_LOGIC_STOP_AFTER_DETECT_M / v_fwd if v_fwd else 0.0,
        "arc_back_s": PARKING_LOGIC_ARC_BACK_M / v_arc if v_arc else 0.0,
        "straight_back_s": PARKING_LOGIC_STRAIGHT_BACK_M / v_sb if v_sb else 0.0,
        "straight_back_mps": v_sb,
        "radius_m": radius,
        "arc_deg": math.degrees(theta),
        "arc_lateral_shift_m": radius * (1.0 - math.cos(theta)),
        "exit_approach_s": PARKING_LOGIC_EXIT_APPROACH_M / v_exit if v_exit else 0.0,
        "exit_right_s": EXIT_RIGHT_DIST / v_exit if v_exit else 0.0,
        "exit_straight_s": EXIT_STRAIGHT_DIST / v_exit if v_exit else 0.0,
        "exit_straight_max_s": EXIT_STRAIGHT_MAX_DIST / v_exit if v_exit else 0.0,
    }


def parking_sim_mount_timing() -> dict:
    """Rear-mount compensation for parking_sim (same reasoning as parking_logic)."""
    return {
        "approach_s": max(0.0, PARKING_SIM_APPROACH_S
                          - parking_mount_shift_s(PARKING_SIM_FORWARD_SPEED)),
        "side_extra_back_s": parking_mount_shift_s(PARKING_SIM_SIDE_EXTRA_BACK_SPEED),
    }


def build_parking_logic_mission(drive_only_s: float | None = None,
                                exit_camera_stop: bool = False) -> ParkingLogicMission:
    """``drive_only_s`` set (--drive-only): stay in SEARCH, never park, stop after it.
    ``exit_camera_stop``: EXIT_STRAIGHT ends on the front-camera stop line, so its
    time is only the safety cap (EXIT_STRAIGHT_MAX_DIST)."""
    plan = parking_logic_plan()
    return ParkingLogicMission(
        ParkingLogicConfig(
            search_only=drive_only_s is not None,
            search_only_max_s=drive_only_s or 0.0,
            raw_angle_for_ros_zero_deg=PARKING_LIDAR_RAW_ANGLE_FOR_ROS_ZERO_DEG,
            min_valid_mm=PARKING_LIDAR_MIN_VALID_MM,
            search_sector_ros_deg=PARKING_LOGIC_SEARCH_SECTOR_ROS_DEG,
            search_detect_mm=PARKING_SEARCH_DETECT_MM,
            detect_hold_s=PARKING_SIM_DETECT_HOLD_SECONDS,
            search_ignore_s=PARKING_LOGIC_SEARCH_IGNORE_S,
            straight_steer=PARKING_STRAIGHT_STEER,
            search_steer=PARKING_LOGIC_SEARCH_STEER,
            exit_straight_steer=PARKING_LOGIC_EXIT_STRAIGHT_STEER,
            arc_steer=PARKING_LOGIC_ARC_STEER,
            search_speed=PARKING_LOGIC_FORWARD_SPEED,
            forward_after_detect_speed=PARKING_LOGIC_FORWARD_AFTER_DETECT_SPEED,
            arc_speed=PARKING_LOGIC_ARC_SPEED,
            straight_back_speed=PARKING_LOGIC_STRAIGHT_BACK_SPEED,
            forward_after_detect_s=plan["forward_after_detect_s"],
            stop_pause_s=PARKING_LOGIC_STOP_PAUSE_S,
            arc_back_s=plan["arc_back_s"],
            straight_back_s=plan["straight_back_s"],
            straight_back_from_lidar=PARKING_LOGIC_STRAIGHT_BACK_FROM_LIDAR,
            park_depth_m=PARKING_LOGIC_PARK_DEPTH_M,
            arc_lateral_shift_m=plan["arc_lateral_shift_m"],
            straight_back_mps=plan["straight_back_mps"],
            lateral_valid_range_m=PARKING_LOGIC_LATERAL_VALID_M,
            park_hold_s=PARK_HOLD_SEC,
            exit_right_steer=EXIT_RIGHT_STEER,
            exit_speed=EXIT_SPEED,
            exit_approach_s=plan["exit_approach_s"],
            exit_right_s=plan["exit_right_s"],
            exit_straight_s=plan["exit_straight_max_s" if exit_camera_stop else "exit_straight_s"],
            straight_back_max_s=(PARKING_LOGIC_STRAIGHT_BACK_MAX_M / plan["straight_back_mps"]
                                 if plan["straight_back_mps"] else 0.0),
        )
    )


def build_parallel_parking_mission() -> ParallelParkingMission:
    plan = parallel_parking_plan()
    return ParallelParkingMission(
        ParallelParkingConfig(
            enabled=PARALLEL_PARKING_ENABLED,
            raw_angle_for_ros_zero_deg=PARKING_LIDAR_RAW_ANGLE_FOR_ROS_ZERO_DEG,
            min_valid_mm=PARKING_LIDAR_MIN_VALID_MM,
            corner_trigger_x_m=plan["corner_x_m"],
            corner_gain_m_per_m=plan["corner_gain"],
            car_band_y_m=PARALLEL_CAR_BAND_Y_M,
            car_band_x_m=PARALLEL_CAR_BAND_X_M,
            rear_stop_mm=PARALLEL_REAR_STOP_MM,
            rear_sector_ros_deg=PARALLEL_REAR_SECTOR_ROS_DEG,
            back_steer=PARALLEL_BACK_STEER,
            arc_steer=PARALLEL_ARC_STEER,
            align_steer=PARALLEL_ALIGN_STEER,
            align_arc_m=plan["align_m"],
            align_pause_s=PARALLEL_ALIGN_PAUSE_S,
            forward_steer=PARKING_LOGIC_EXIT_STRAIGHT_STEER,
            back_speed=PARALLEL_BACK_SPEED,
            arc_speed=PARALLEL_ARC_SPEED,
            exit_speed=PARALLEL_EXIT_SPEED,
            back_mps=parking_pwm_to_mps(PARALLEL_BACK_SPEED),
            arc_mps=parking_pwm_to_mps(PARALLEL_ARC_SPEED),
            exit_mps=parking_pwm_to_mps(PARALLEL_EXIT_SPEED),
            back_search_max_m=PARALLEL_BACK_SEARCH_MAX_M,
            after_detect_m=PARALLEL_AFTER_DETECT_M,
            arc_m=plan["arc_m"],
            straight_in_m=plan["straight_m"],
            exit_straight_m=PARALLEL_EXIT_STRAIGHT_M,
            arc_from_lateral=PARALLEL_ARC_FROM_LATERAL,
            lateral_nominal_m=PARALLEL_LATERAL_NOMINAL_M,
            arc_gain_m_per_m=0.0,
            straight_gain_m_per_m=plan["straight_gain"],
            straight_adjust_max_m=PARALLEL_STRAIGHT_ADJUST_MAX_M,
            park_hold_s=PARALLEL_HOLD_SEC,
        )
    )


def build_parking_line_config() -> ParkingLineConfig:
    return ParkingLineConfig(
        roi_top_ratio=PARKING_LINE_ROI_TOP_RATIO,
        white_thresh=PARKING_LINE_WHITE_THRESH,
        hough_threshold=PARKING_LINE_HOUGH_THRESHOLD,
        min_line_frac=PARKING_LINE_MIN_LINE_FRAC,
        max_gap_px=PARKING_LINE_MAX_GAP_PX,
        vertical_max_dev_deg=PARKING_LINE_VERTICAL_MAX_DEV_DEG,
        horizontal_min_dev_deg=PARKING_LINE_HORIZONTAL_MIN_DEV_DEG,
        horizontal_max_y_ratio=PARKING_LINE_HORIZONTAL_MAX_Y_RATIO,
        horizontal_min_len_frac=PARKING_LINE_HORIZONTAL_MIN_LEN_FRAC,
        merge_x_tol_px=PARKING_LINE_MERGE_X_TOL_PX,
        merge_angle_tol_deg=PARKING_LINE_MERGE_ANGLE_TOL_DEG,
        max_lines=PARKING_LINE_MAX_LINES,
        extend_thickness_px=PARKING_LINE_EXTEND_THICKNESS_PX,
        erase_thickness_px=PARKING_LINE_ERASE_THICKNESS_PX,
    )


def build_parking_logic_guide_line_config() -> ParkingLineConfig:
    """parking_logic front guide: same as the shared guide config, with the
    looser PARKING_LOGIC_GUIDE_* detection thresholds."""
    return replace(
        build_parking_guide_line_config(),
        white_thresh=PARKING_LOGIC_GUIDE_WHITE_THRESH,
        hough_threshold=PARKING_LOGIC_GUIDE_HOUGH_THRESHOLD,
        min_line_frac=PARKING_LOGIC_GUIDE_MIN_LINE_FRAC,
        max_gap_px=PARKING_LOGIC_GUIDE_MAX_GAP_PX,
    )


def build_right_line_guide() -> RightLineGuide:
    return RightLineGuide(
        RightLineGuideConfig(
            roi_left_ratio=RIGHT_GUIDE_ROI_LEFT_RATIO,
            roi_top_ratio=RIGHT_GUIDE_ROI_TOP_RATIO,
            white_thresh=RIGHT_GUIDE_WHITE_THRESH,
            hough_threshold=RIGHT_GUIDE_HOUGH_THRESHOLD,
            min_line_frac=RIGHT_GUIDE_MIN_LINE_FRAC,
            max_bev_angle_deg=RIGHT_GUIDE_MAX_ANGLE_DEG,
            bev_enabled=RIGHT_GUIDE_BEV_ENABLED,
            bev_src_bottom_left=RIGHT_GUIDE_BEV_SRC_BOTTOM_LEFT,
            bev_src_bottom_right=RIGHT_GUIDE_BEV_SRC_BOTTOM_RIGHT,
            bev_src_top_right=RIGHT_GUIDE_BEV_SRC_TOP_RIGHT,
            bev_src_top_left=RIGHT_GUIDE_BEV_SRC_TOP_LEFT,
            bev_ground_width_m=RIGHT_GUIDE_BEV_GROUND_WIDTH_M,
            slot_width_m=PARKING_SLOT_WIDTH,
            car_center_offset_m=RIGHT_GUIDE_CAR_CENTER_OFFSET_M,
            lookahead_ratio=RIGHT_GUIDE_LOOKAHEAD_RATIO,
            k_lateral=RIGHT_GUIDE_K_LAT,
            k_heading=RIGHT_GUIDE_K_HEAD,
            k_lateral_d=RIGHT_GUIDE_K_LAT_D,
            steer_sign=RIGHT_GUIDE_STEER_SIGN,
            steer_limit=RIGHT_GUIDE_STEER_LIMIT,
            ema_alpha=RIGHT_GUIDE_EMA_ALPHA,
            lost_timeout_s=RIGHT_GUIDE_LOST_TIMEOUT_S,
        )
    )


def apply_right_line_guide(guide: RightLineGuide, frame, command: DriveCommand, active: bool, trim: int = 0,
                           allow_slow: bool = True):
    """오른쪽 선 가이드를 한 프레임 돌리고, active(첫 직진 주행 중)일 때만 명령에 반영한다.

    - tracking/holding: 조향만 가이드 값(+trim)으로 바꾼다 (속도는 상태머신 값 그대로).
    - lost: 오래 못 보면 감속 또는 정지 (RIGHT_GUIDE_LOST_ACTION).
    반환: (command, result)
    """
    if isinstance(guide, LanePairGuide):
        # 출발 전(active=False)에는 지금 왼쪽 선 위치를 "유지할 옆 위치"로 계속 갱신한다.
        result = guide.update(frame, draw=RIGHT_GUIDE_DEBUG_DRAW, capture_hold=not active)
    else:
        result = guide.update(frame, draw=RIGHT_GUIDE_DEBUG_DRAW)
    if not active or command.speed == 0:
        return command, result
    if isinstance(guide, LanePairGuide) and LANE_GUIDE_ONE_LINE_MODE != "width":
        # One line left: do not keep chasing a centre built from a remembered lane width.
        now = time.monotonic()
        hist = getattr(guide, "_both_steer_hist", None)
        if hist is None:
            hist = guide._both_steer_hist = []
        if result.state == "both" and result.steer is not None:
            hist.append((now, result.steer))
            while hist and now - hist[0][0] > LANE_GUIDE_ONE_LINE_HOLD_WINDOW_S:
                hist.pop(0)
        elif result.state in ("left_only", "right_only"):
            if LANE_GUIDE_ONE_LINE_MODE == "heading" and result.heading is not None:
                one = clamp(round(LANE_GUIDE_STEER_SIGN * LANE_GUIDE_K_HEAD * result.heading),
                            -LANE_GUIDE_STEER_LIMIT, LANE_GUIDE_STEER_LIMIT)
                tag = "heading"
            else:
                vals = sorted(v for _t, v in hist)
                one = vals[len(vals) // 2] if vals else 0      # never saw both lines: trim only
                tag = "hold"
            steer = int(clamp(one + trim, -100, 100))
            return DriveCommand(steer=steer, speed=command.speed,
                                reason=command.reason + f"+rguide_{result.state}_{tag}"), result
    if result.steer is not None:
        steer = int(clamp(result.steer + trim, -100, 100))
        return DriveCommand(steer=steer, speed=command.speed,
                            reason=command.reason + f"+rguide_{result.state}"), result
    if result.state != "lost" or not allow_slow:
        # 잠깐 안 보임, 또는 감속하면 안 되는 구간(정지점까지 직진: 시간=거리라서
        # 속도를 바꾸면 정지 위치가 틀어진다) -> 상태머신 명령 그대로
        return command, result
    # lost: 선을 계속 못 찾으면 그대로 달리지 않도록 감속/정지 (조향은 상태머신 값 유지)
    scale = 0.0 if RIGHT_GUIDE_LOST_ACTION == "stop" else RIGHT_GUIDE_LOST_SPEED_SCALE
    return DriveCommand(steer=command.steer, speed=int(round(command.speed * scale)),
                        reason=command.reason + f"+rguide_lost_{RIGHT_GUIDE_LOST_ACTION}"), result


class FrontGuideLog:
    """Records the first straight (front lane guide): one csv row per frame and the raw
    front frame every ``every`` frames, in Log/front_<time>/.  Opened on first use."""

    def __init__(self, root: Path, every: int = 5):
        self.root, self.every = Path(root), max(1, int(every))
        self.dir: Path | None = None
        self.file = None
        self.n = 0
        self.t0 = 0.0

    def log(self, frame_bgr, result, command: DriveCommand, phase: str, frame_count: int) -> None:
        if self.dir is None:
            self.dir = self.root / ("front_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
            self.dir.mkdir(parents=True, exist_ok=True)
            self.file = open(self.dir / "front_guide.csv", "w", encoding="utf-8")
            self.file.write("t_s,frame,phase,state,n_left,n_right,lateral,heading,guide_steer,applied_steer,speed,reason" + chr(10))
            self.t0 = time.monotonic()
            print(f"[front-guide] recording the first straight to {self.dir}", flush=True)
        self.n += 1
        lat = "" if getattr(result, "lateral", None) is None else f"{result.lateral:.4f}"
        head = "" if getattr(result, "heading", None) is None else f"{result.heading:.4f}"
        gs = "" if result.steer is None else str(result.steer)
        self.file.write(f"{time.monotonic() - self.t0:.3f},{frame_count},{phase},{result.state},"
                        f"{getattr(result, 'n_left', '')},{getattr(result, 'n_right', '')},{lat},{head},{gs},"
                        f"{command.steer},{command.speed},{command.reason}" + chr(10))
        if self.n % self.every == 1 and frame_bgr is not None:
            cv2.imwrite(str(self.dir / f"raw_{self.n:05d}.jpg"), frame_bgr)
            self.file.flush()

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
            self.file = None


def show_right_line_guide(result, window: str, phase: str, command: DriveCommand) -> None:  # 두 가이드 공용
    """디버그: 검출한 오른쪽 선, 추정 중앙선, 차량 중심 + HUD (원본 창과 BEV 창)."""
    if result.debug is None:
        return
    vis = result.debug
    hud = f"phase={phase} applied={command.steer:+d} spd={command.speed:+d} {command.reason}"
    y = vis.shape[0] - 12
    cv2.putText(vis, hud, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(vis, hud, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
    cv2.imshow(window, vis)
    if getattr(result, "bev_debug", None) is not None:
        cv2.imshow(window + " BEV", result.bev_debug)


def build_rear_lane_pair_guide() -> LanePairGuide:
    """Two-line guide for the REAR camera: same detection, own lateral target."""
    guide = build_lane_pair_guide()
    guide.cfg = replace(guide.cfg, lateral_mode="center", target_ratio=REAR_GUIDE_TARGET_RATIO,
                        horizon_y_ratio=REAR_GUIDE_HORIZON_Y_RATIO,
                        vp_tol_ratio=REAR_GUIDE_VP_TOL_RATIO,
                        # never learn the horizon here: the "left" line in the rear view is
                        # not an aisle line, and one bad pair moves the horizon by 100+ px
                        learn_horizon=False)
    return guide


def build_lane_pair_guide() -> LanePairGuide:
    return LanePairGuide(
        LanePairGuideConfig(
            roi_top_ratio=LANE_GUIDE_ROI_TOP_RATIO,
            white_thresh=LANE_GUIDE_WHITE_THRESH,
            tophat_thresh=LANE_GUIDE_TOPHAT_THRESH,
            hough_threshold=LANE_GUIDE_HOUGH_THRESHOLD,
            min_line_frac=LANE_GUIDE_MIN_LINE_FRAC,
            min_lean_deg=LANE_GUIDE_MIN_LEAN_DEG,
            max_lean_deg=LANE_GUIDE_MAX_LEAN_DEG,
            car_center_x_ratio=LANE_GUIDE_CAR_CENTER_X_RATIO,
            horizon_y_ratio=LANE_GUIDE_HORIZON_Y_RATIO,
            vp_tol_ratio=LANE_GUIDE_VP_TOL_RATIO,
            lateral_mode=LANE_GUIDE_LATERAL_MODE,
            target_ratio=LANE_GUIDE_TARGET_RATIO,
            k_lateral=LANE_GUIDE_K_LAT,
            k_heading=LANE_GUIDE_K_HEAD,
            k_lateral_d=LANE_GUIDE_K_LAT_D,
            steer_sign=LANE_GUIDE_STEER_SIGN,
            steer_limit=LANE_GUIDE_STEER_LIMIT,
            ema_alpha=LANE_GUIDE_EMA_ALPHA,
            hold_s=LANE_GUIDE_HOLD_S,
            lost_timeout_s=LANE_GUIDE_LOST_TIMEOUT_S,
            default_lane_width_ratio=LANE_GUIDE_DEFAULT_WIDTH_RATIO,
        )
    )


def build_front_guide():
    """PARKING_GUIDE_METHOD 에 맞는 전방 가이드 (left_vp 면 None: 예전 코드 경로)."""
    if PARKING_GUIDE_METHOD == "lane_pair":
        return build_lane_pair_guide()
    if PARKING_GUIDE_METHOD == "right_line":
        return build_right_line_guide()
    return None


def build_parking_guide_line_config() -> ParkingLineConfig:
    # parking_sim 첫 직진 가이드용 전처리: 왼쪽 ROI + horizontal 지움 + 대시 연장.
    # 검출 파라미터(흰색 임계 등)는 parking_logic의 PARKING_LINE_*를 공유한다.
    return ParkingLineConfig(
        roi_top_ratio=PARKING_GUIDE_ROI_TOP_RATIO,
        keep_left_ratio=PARKING_GUIDE_ROI_LEFT_RATIO,
        white_thresh=PARKING_LINE_WHITE_THRESH,
        hough_threshold=PARKING_LINE_HOUGH_THRESHOLD,
        min_line_frac=PARKING_LINE_MIN_LINE_FRAC,
        max_gap_px=PARKING_LINE_MAX_GAP_PX,
        vertical_max_dev_deg=PARKING_GUIDE_VERTICAL_MAX_DEV_DEG,
        horizontal_min_dev_deg=PARKING_GUIDE_HORIZONTAL_MIN_DEV_DEG,
        merge_x_tol_px=PARKING_LINE_MERGE_X_TOL_PX,
        merge_angle_tol_deg=PARKING_LINE_MERGE_ANGLE_TOL_DEG,
        max_lines=PARKING_LINE_MAX_LINES,
        extend_thickness_px=PARKING_LINE_EXTEND_THICKNESS_PX,
        erase_thickness_px=PARKING_LINE_ERASE_THICKNESS_PX,
    )


# 주차 단계 이름(콘솔 로그용).
PARKING_PHASE_KO = {
    "SEARCH": "첫 차 탐색 직진",
    "FORWARD_AFTER_DETECT": "첫 차 감지 후 정지점까지 직진",
    "STOP_PAUSE": "정지(바퀴 우측 미리 꺾기)",
    "PARKED": "주차 완료 정지 유지",
    "PARK_HOLD": "주차 완료 정지",
    "EXIT_RIGHT": "출차 우 조향 전진",
    "EXIT_STRAIGHT": "출차 직진",
    "EXIT_DONE": "출차 완료 -> 다음 주행",
    "REVERSE_BACK": "우 풀락 후진",
    "TURN_LEFT": "좌 풀락 전진",
    "LINE_FOLLOW": "후방캠 주차선 추종 후진",
    "FINAL_BACK": "마지막 직선 후진",
    "APPROACH": "첫 차 통과 후 직진",
    "SWING": "좌 풀락 전진(스윙)",
    "GEAR_PAUSE": "정지(우 조향 준비)",
    "ARC_BACK": "우 풀락 곡선 후진",
    "STRAIGHT_BACK": "직선 후진",
    "PARKED_PAUSE": "주차 완료 정지",
    "EXIT_APPROACH": "출차 직진",
    "EXIT_ARC": "출차 우 풀락 전진",
    "DONE": "완료(직진)",
    "ABORTED": "중단(안전 정지)",
}


PARALLEL_PHASE_KO = {
    "START_PAUSE": "정지(평행주차 시작)",
    "BACK_SEARCH": "직선 후진(왼쪽 차 탐색)",
    "BACK_AFTER_DETECT": "왼쪽 차 감지 후 직선 후진",
    "ARC_PAUSE": "정지(바퀴 좌측 미리 꺾기)",
    "ARC_IN": "좌 풀락 후진(비스듬히 진입)",
    "STRAIGHT_IN": "직선 후진(칸 진입)",
    "ARC_ALIGN": "우 풀락 후진(각도 펴기)",
    "PARK_HOLD": "주차 완료 정차",
    "EXIT_ALIGN": "출차 우 풀락 전진",
    "EXIT_STRAIGHT_OUT": "출차 직선 전진",
    "EXIT_ARC": "출차 좌 풀락 전진",
    "EXIT_STRAIGHT": "출차 직진",
    "DONE": "완료(정지)",
    "ABORTED": "중단(왼쪽 차 못 찾음, 정지)",
}


def parking_phase_label(state) -> str:
    """'3/10 REVERSE_BACK(우 풀락 후진)' — step number in the enum's order."""
    members = list(type(state))
    ko = PARALLEL_PHASE_KO if type(state).__name__ == "ParallelParkingState" else PARKING_PHASE_KO
    return (
        f"{members.index(state) + 1}/{len(members)} "
        f"{state.name}({ko.get(state.name, '')})"
    )


class ParkingPhaseLogger:
    """Prints a line every time the parking mission moves to a new phase."""

    def __init__(self, tag: str):
        self.tag = tag
        self.prev = None
        self.start_s: float | None = None
        self.phase_start_s: float | None = None

    def update(self, state, command: DriveCommand, frame_count: int) -> None:
        if state == self.prev:
            return
        now = time.monotonic()
        if self.start_s is None:
            self.start_s = now
        if self.prev is None:
            print(f"[{self.tag}] START  -> {parking_phase_label(state)}  "
                  f"(frame={frame_count})", flush=True)
        else:
            print(
                f"[{self.tag}] PHASE  {parking_phase_label(self.prev)} "
                f"({now - self.phase_start_s:.1f}s)  ->  {parking_phase_label(state)}  "
                f"t={now - self.start_s:.1f}s frame={frame_count} "
                f"steer={command.steer:+d} speed={command.speed:+d}",
                flush=True,
            )
        self.prev = state
        self.phase_start_s = now


def build_timed_parking_mission() -> TimedParkingMission:
    timing = parking_sim_mount_timing()
    return TimedParkingMission(
        TimedParkingConfig(
            enabled=True,
            raw_angle_for_ros_zero_deg=PARKING_LIDAR_RAW_ANGLE_FOR_ROS_ZERO_DEG,
            min_valid_mm=PARKING_LIDAR_MIN_VALID_MM,
            side_extra_back_s=timing["side_extra_back_s"],
            side_extra_back_speed=PARKING_SIM_SIDE_EXTRA_BACK_SPEED,
            search_sector_ros_deg=PARKING_SEARCH_SECTOR_ROS_DEG,
            left_sector_ros_deg=PARKING_LEFT_SECTOR_ROS_DEG,
            right_sector_ros_deg=PARKING_RIGHT_SECTOR_ROS_DEG,
            search_detect_mm=PARKING_SEARCH_DETECT_MM,
            side_detect_mm=PARKING_SIDE_DETECT_MM,
            detect_hold_s=PARKING_SIM_DETECT_HOLD_SECONDS,
            clear_hold_s=PARKING_SIM_CLEAR_HOLD_SECONDS,
            side_hold_s=PARKING_SIM_SIDE_HOLD_SECONDS,
            search_ignore_s=PARKING_SIM_SEARCH_IGNORE_S,
            swing_steer=PARKING_SIM_SWING_STEER,
            arc_steer=PARKING_SIM_ARC_STEER,
            straight_steer=PARKING_STRAIGHT_STEER,
            forward_speed=PARKING_SIM_FORWARD_SPEED,
            reverse_speed=PARKING_SIM_REVERSE_SPEED,
            straight_back_speed=PARKING_SIM_STRAIGHT_BACK_SPEED,
            approach_s=timing["approach_s"],
            swing_s=PARKING_SIM_SWING_S,
            gear_pause_s=PARKING_SIM_GEAR_PAUSE_SECONDS,
            arc_s=PARKING_SIM_ARC_S,
            straight_back_max_s=PARKING_SIM_STRAIGHT_BACK_MAX_SECONDS,
            parked_pause_s=PARKING_SIM_PARKED_PAUSE_S,
            exit_approach_s=PARKING_SIM_EXIT_APPROACH_S,
            exit_arc_s=PARKING_SIM_EXIT_ARC_S,
            exit_arc_steer=PARKING_SIM_EXIT_ARC_STEER,
        )
    )


# Traffic light stop gating. 0.0 = stop on ANY red regardless of bbox size.
# Red latches the stop (TrafficLightLatch); only a visible green releases it.
TRAFFIC_LIGHT_STOP_AREA_RATIO = 0.0
# A red light only latches the stop once its bbox width reaches this fraction of
# the frame width (0.70 = 70%).  Prevents stopping on a light that is only
# partly in view.  0.0 disables.  Green always releases regardless of size.
TRAFFIC_LIGHT_STOP_WIDTH_RATIO = 0.35
# Stop-line mode.  True -> a red light stops the car only when the white stop
# line crossing lane1/lane2 AND the crosswalk stripes beyond it are detected,
# and the line has reached TRAFFIC_LINE_STOP_GAP_RATIO.  False -> width gate above.
TRAFFIC_LINE = True
# Distance kept to the stop line (the white line on the CAR side of the
# crosswalk stripes): stop when the gap between the frame bottom (car) and the
# line, measured at frame centre along the tilted line, is <= this ratio of the
# frame height.  LARGER = stops farther from the line.  Orange guide on screen.
TRAFFIC_LINE_STOP_GAP_RATIO = 0.4
STOP_LINE_CONFIG = StopLineConfig(
    white_min_value=160,
    white_max_saturation=120,
    crosswalk_min_stripes=3,
    line_min_length_ratio=0.35,
    require_crosswalk=True,
)
# After a green is seen, ignore the traffic light (any red) for this long.
TRAFFIC_LIGHT_GREEN_COOLDOWN_SECONDS = 10.0

# YOLO lane model. Use a lane-trained Ultralytics .pt file, not a generic COCO model.
YOLO_MODEL_PATH = BASE_DIR / "models" / "yolo" / "final_openvino_model"
# YOLO_MODEL_PATH = BASE_DIR / "models" / "yolo" / "final.pt"
# "auto" -> NVIDIA GPU (device 0) when CUDA is available, else "cpu".
# Force with "cpu" / "0", or on the command line: --device cpu|0|auto.
YOLO_DEVICE = "cpu"  # CPU(OpenVINO) 고정. GPU 를 쓰려면 "auto" 또는 "0"
# Swap each model path to the file that fits the device:
#   CPU -> <name>_openvino_model, GPU -> <name>.engine (TensorRT) or <name>.pt
YOLO_AUTO_MODEL_FORMAT = True
# FP16 inference on GPU (ignored on CPU).
YOLO_GPU_HALF = True
YOLO_IMAGE_SIZE = 640
YOLO_CONFIDENCE = 0.25
YOLO_IOU = 0.45
YOLO_CLASS_NAMES = ("car", "obstacle", "lane1", "lane2", "traffic_light")
YOLO_FRAME_SKIP = 1
YOLO_MIN_POINTS_PER_LANE = 3
YOLO_MIN_VALID_Y_SPAN_RATIO = 0.08
YOLO_MASK_SAMPLE_STEP_PX = 6
YOLO_SKELETON_ENABLED = True
YOLO_SKELETON_BRIDGE_GAP_PX = 17
YOLO_DASHED_MERGE_MAX_X_GAP_RATIO = 0.12
YOLO_CURVE_FIT_DEGREE = 2
YOLO_SOLIDIFY_STEP_PX = 6
YOLO_FIT_OUTLIER_REJECTION_PX = 35.0
YOLO_SEGMENTATION_MODE = "lane_area"  # "lane_area" follows lane1/lane2 area centers. "drivable_area" follows one road mask.
YOLO_DRIVABLE_MIN_ROW_WIDTH_RATIO = 0.05
YOLO_DRIVABLE_EDGE_PERCENTILE = 2.0
YOLO_TARGET_LANE_PAIR = "right"  # "right"=right lane, "left"=left lane, "closest"=nearest pair.
YOLO_TARGET_PATH_MODE = "closest_line"  # "closest_line" follows one line. "lane_center" follows the lane pair center.
YOLO_LANE_PAIR_SELECT_Y_RATIO = 0.78
YOLO_LANE_PAIR_TARGET_OFFSET_RATIO = -0.03
YOLO_DISPLAY_BIRD_EYE_VIEW = True

# Camera/IPM preprocessing. Bird-eye source points are image ratios in this order:
# bottom-left, bottom-right, top-right, top-left.
ROI_ENABLED = False
ROI_TOP_RATIO = 0.0
ROI_BOTTOM_RATIO = 1.0
ROI_LEFT_RATIO = 0.0
ROI_RIGHT_RATIO = 1.0
BIRD_EYE_ENABLED = False
BIRD_EYE_SRC_BOTTOM_LEFT = (0.10, 0.98)
BIRD_EYE_SRC_BOTTOM_RIGHT = (0.90, 0.98)
BIRD_EYE_SRC_TOP_RIGHT = (0.62, 0.35)
BIRD_EYE_SRC_TOP_LEFT = (0.38, 0.35)
BIRD_EYE_DST_MARGIN_RATIO = 0.18
BIRD_EYE_MASK_SOURCE_POLYGON = True

# Shared lane geometry
DEFAULT_LANE_WIDTH_RATIO = 0.50
MIN_LANE_WIDTH_RATIO = 0.35
MAX_LANE_WIDTH_RATIO = 0.65

# Driving controller. Positive steer means right.
CONTROL_MODE = "contest"  # "contest" uses angle/position weights.
MIN_SPEED = 230
MAX_SPEED = 255
MIN_LANE_CONFIDENCE_TO_DRIVE = 0.45
CONTEST_ANGLE_WEIGHT = 0.4
CONTEST_POSITION_WEIGHT = 0.05
CONTEST_STEERING_ANGLE_NORM_DEG = 50.0
CONTEST_STEER_LIMIT = 10.0
# 차를 직선 차선 정중앙에 똑바로 세웠을 때 HUD에 나오는 offset= 값을 그대로 넣는다.
# 0.0 = 보정 없음. 이 값만큼을 '중앙'으로 보고 주행한다.
CONTEST_CENTER_OFFSET_NORM = 0.005

# Common steering limits & safety
MAX_STEER = 100
REVERSE_STEER = False
MAX_HOLD_FRAMES = 6
HOLD_DECEL_STEP = 6

# Manual mode (--mode manual): hold-to-drive, KartRider style (pynput).
MANUAL_DRIVE_POWER = 150    # W/S = forward/back, fixed 150 PWM WHILE HELD
MANUAL_STEER_POWER = 100    # A/D = steer, fixed +/-100 WHILE HELD
# Legacy tap values (only the space->manual fallback inside the auto loop).
MANUAL_SPEED_STEP = 10
MANUAL_STEER_HOLD_MS = 180

# Frame capture (--capture-frame; in manual mode press 'c' to start/stop).
CAPTURE_DIR = BASE_DIR / "captures"
CAPTURE_FPS = 30

# Display/logging
DISPLAY_ENABLED = True
SHOW_MASK_WINDOW = False
LOG_ENABLED = False
LOG_DIR = BASE_DIR / "Log"
SAVE_EVERY_N_FRAMES = 5
PRINT_EVERY_N_FRAMES = 15

# t/T, plus the Korean IME keys on the same physical key (ㅅ/ㅆ), so start works
# even when the keyboard is left in Korean input mode.
START_KEYS = (ord("t"), ord("T"), ord("ㅅ"), ord("ㅆ"))
# q/Q and the Korean IME keys on the same physical key (ㅂ/ㅃ) all quit.
QUIT_KEYS = (ord("q"), ord("Q"), ord("ㅂ"), ord("ㅃ"))


class GlobalQuitKey:
    """Physical Q key anywhere (any focused window, Korean or English input) -> quit.

    The console key read only works while main.py's own console window has the
    focus, and cv2.waitKey only while an OpenCV window has it; with the Korean
    IME on, 'q' also arrives as 'ㅂ'.  This pynput listener checks the virtual
    key code (0x51 = Q), which does not depend on focus or input language.
    """

    VK_Q = 0x51

    def __init__(self) -> None:
        self._pressed = threading.Event()
        self._listener = None

    def start(self) -> bool:
        try:
            from pynput import keyboard
        except Exception as exc:  # pragma: no cover - optional dependency
            print(f"Global q key unavailable ({exc}); use q in the console or video window.")
            return False

        def on_press(key) -> None:
            vk = getattr(key, "vk", None)
            ch = getattr(key, "char", None)
            if vk == self.VK_Q or (ch and ord(ch[0]) in QUIT_KEYS):
                self._pressed.set()

        self._listener = keyboard.Listener(on_press=on_press)
        self._listener.daemon = True
        self._listener.start()
        return True

    def requested(self) -> bool:
        return self._pressed.is_set()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()


_QUIT_KEY: GlobalQuitKey | None = None


def parse_ratio_point(value: str) -> tuple[float, float]:
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("expected x,y ratio pair, for example 0.38,0.35")
    try:
        x_ratio = float(parts[0])
        y_ratio = float(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ratio point values must be numbers") from exc
    if not 0.0 <= x_ratio <= 1.0 or not 0.0 <= y_ratio <= 1.0:
        raise argparse.ArgumentTypeError("ratio point values must be between 0.0 and 1.0")
    return x_ratio, y_ratio


def is_start_key(key: int) -> bool:
    return key in START_KEYS


def _free_manual_command(free_input) -> DriveCommand:
    """Hold-to-drive command from held W/S/A/D keys, for the --free-manual
    waiting phase (before the mode is started with 't')."""
    speed = (
        MANUAL_DRIVE_POWER if free_input.held("w")
        else -MANUAL_DRIVE_POWER if free_input.held("s")
        else 0
    )
    steer = (
        MANUAL_STEER_POWER if free_input.held("d")
        else -MANUAL_STEER_POWER if free_input.held("a")
        else 0
    )
    return DriveCommand(steer=steer, speed=speed, reason="free_manual")


class ManualInput:
    """System-wide keyboard state for hold-to-drive manual mode (pynput).

    Listens globally so keys register even without the OpenCV window focused;
    'q' quits and 'c' toggles capture from anywhere. Only used in --mode manual.
    """

    def __init__(self) -> None:
        self._held = set()
        self._quit = False
        self._toggle_capture = False
        self._lock = threading.Lock()
        self._listener = None

    def start(self) -> None:
        from pynput import keyboard

        self._listener = keyboard.Listener(
            on_press=self._on_press, on_release=self._on_release
        )
        self._listener.daemon = True
        self._listener.start()

    @staticmethod
    def _char(key):
        try:
            return key.char.lower()
        except AttributeError:
            return None

    def _on_press(self, key) -> None:
        c = self._char(key)
        if c is None:
            return
        with self._lock:
            if c in ("w", "s", "a", "d"):
                self._held.add(c)
            elif c == "q":
                self._quit = True
            elif c == "c":
                self._toggle_capture = True

    def _on_release(self, key) -> None:
        c = self._char(key)
        if c is None:
            return
        with self._lock:
            self._held.discard(c)

    def held(self, c: str) -> bool:
        with self._lock:
            return c in self._held

    def quit_requested(self) -> bool:
        with self._lock:
            return self._quit

    def take_capture_toggle(self) -> bool:
        with self._lock:
            v = self._toggle_capture
            self._toggle_capture = False
            return v

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()


def read_console_key() -> int:
    # Physical Q pressed in any window (GlobalQuitKey) -> every loop's "q" branch.
    if _QUIT_KEY is not None and _QUIT_KEY.requested():
        return ord("q")
    try:
        import msvcrt
    except ImportError:
        return -1

    if not msvcrt.kbhit():
        return -1
    key = msvcrt.getwch()
    if key in ("\x00", "\xe0"):
        msvcrt.getwch()
        return -1
    if ord(key) in QUIT_KEYS:
        return ord("q")
    return ord(key)


def _format_obstacle_debug(status: dict) -> str:
    """One-line dump of every gate the obstacle trigger depends on."""

    def flag(value) -> str:
        return "T" if value else "F"

    def num(value, fmt: str) -> str:
        return "NA" if value is None else format(value, fmt)

    sector = status.get("lidar_sector_ros", (None, None))
    if status.get("use_lidar"):
        proximity = (
            f"lidar={num(status.get('lidar_mm'), '.0f')}mm near={flag(status.get('lidar_near'))} "
            f"sect_ros=({sector[0]},{sector[1]}) thr={num(status.get('lidar_dist_thresh_mm'), '.0f')}"
        )
    else:
        proximity = (
            f"far_y={num(status.get('car_far_y_ratio'), '.3f')}"
            f">={num(status.get('camera_trigger_far_y_ratio'), '.3f')}"
        )
    return (
        f"phase={status.get('phase')} active={flag(status.get('active'))} "
        f"mode={'lidar' if status.get('use_lidar') else 'cam'} "
        f"lane={status.get('current_lane')} "
        f"cam={flag(status.get('camera_car'))}(conf={num(status.get('car_conf'), '.2f')}) "
        f"{proximity} "
        f"cnt={status.get('trigger_counter')}/{status.get('trigger_frames')} "
        f"present={flag(status.get('present'))} alert={flag(status.get('alert'))} "
        f"WHY={status.get('reason')} "
        f"src={status.get('source_lane')} shift_steer={status.get('shift_steer')} "
        f"head={num(status.get('heading_deg'), '.1f')} off={num(status.get('offset_norm'), '.2f')} "
        f"raw={status.get('raw_lane_label', '')!r}"
    )


def apply_obstacle_mission_override(
    base_command: DriveCommand,
    mission_command: DriveCommand | None,
    safety: SafetyDecision,
) -> DriveCommand:
    if mission_command is None:
        return base_command
    if safety.reason == "traffic_light_stop":
        return base_command
    return mission_command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CTRL_ZERO camera/LiDAR/Arduino autonomous driving runtime.")
    parser.add_argument("--mode", choices=("vision", "manual", "auto", "parking_sim", "parking_logic"), default=RUN_MODE)
    parser.add_argument("--backend", choices=("yolo",), default=LANE_BACKEND)
    parser.add_argument("--yolo-model", type=Path, default=YOLO_MODEL_PATH)
    parser.add_argument("--device", default=YOLO_DEVICE, help="auto | cpu | 0 (GPU index)")
    parser.add_argument("--yolo-frame-skip", type=int, default=YOLO_FRAME_SKIP)
    parser.add_argument("--yolo-imgsz", type=int, default=YOLO_IMAGE_SIZE)
    parser.add_argument("--yolo-conf", type=float, default=YOLO_CONFIDENCE)
    parser.add_argument("--yolo-iou", type=float, default=YOLO_IOU)
    parser.add_argument("--yolo-classes", default=",".join(YOLO_CLASS_NAMES))
    parser.add_argument("--yolo-min-points", type=int, default=YOLO_MIN_POINTS_PER_LANE)
    parser.add_argument("--yolo-min-y-span", type=float, default=YOLO_MIN_VALID_Y_SPAN_RATIO)
    parser.add_argument("--yolo-mask-step", type=int, default=YOLO_MASK_SAMPLE_STEP_PX)
    parser.add_argument("--yolo-skeleton", action=argparse.BooleanOptionalAction, default=YOLO_SKELETON_ENABLED)
    parser.add_argument("--yolo-bridge-gap", type=int, default=YOLO_SKELETON_BRIDGE_GAP_PX)
    parser.add_argument("--yolo-merge-gap-ratio", type=float, default=YOLO_DASHED_MERGE_MAX_X_GAP_RATIO)
    parser.add_argument("--yolo-curve-degree", type=int, default=YOLO_CURVE_FIT_DEGREE)
    parser.add_argument("--yolo-solid-step", type=int, default=YOLO_SOLIDIFY_STEP_PX)
    parser.add_argument("--yolo-fit-outlier-px", type=float, default=YOLO_FIT_OUTLIER_REJECTION_PX)
    parser.add_argument("--yolo-segmentation-mode", choices=("lane_area", "drivable_area", "lane_lines"), default=YOLO_SEGMENTATION_MODE)
    parser.add_argument("--yolo-drivable-min-row-width", type=float, default=YOLO_DRIVABLE_MIN_ROW_WIDTH_RATIO)
    parser.add_argument("--yolo-drivable-edge-percentile", type=float, default=YOLO_DRIVABLE_EDGE_PERCENTILE)
    parser.add_argument("--yolo-target-lane-pair", choices=("right", "left", "closest", "center", "split"), default=YOLO_TARGET_LANE_PAIR)
    parser.add_argument("--yolo-target-path", choices=("closest_line", "left_line", "right_line", "lane_center"), default=YOLO_TARGET_PATH_MODE)
    parser.add_argument("--yolo-pair-select-y", type=float, default=YOLO_LANE_PAIR_SELECT_Y_RATIO)
    parser.add_argument("--yolo-pair-target-offset", type=float, default=YOLO_LANE_PAIR_TARGET_OFFSET_RATIO)
    parser.add_argument("--yolo-display-bird-eye", action=argparse.BooleanOptionalAction, default=YOLO_DISPLAY_BIRD_EYE_VIEW)
    parser.add_argument("--roi", action=argparse.BooleanOptionalAction, default=ROI_ENABLED)
    parser.add_argument("--roi-top", type=float, default=ROI_TOP_RATIO)
    parser.add_argument("--roi-bottom", type=float, default=ROI_BOTTOM_RATIO)
    parser.add_argument("--roi-left", type=float, default=ROI_LEFT_RATIO)
    parser.add_argument("--roi-right", type=float, default=ROI_RIGHT_RATIO)
    parser.add_argument("--bird-eye", action=argparse.BooleanOptionalAction, default=BIRD_EYE_ENABLED)
    parser.add_argument("--bird-eye-src-bottom-left", type=parse_ratio_point, default=BIRD_EYE_SRC_BOTTOM_LEFT)
    parser.add_argument("--bird-eye-src-bottom-right", type=parse_ratio_point, default=BIRD_EYE_SRC_BOTTOM_RIGHT)
    parser.add_argument("--bird-eye-src-top-right", type=parse_ratio_point, default=BIRD_EYE_SRC_TOP_RIGHT)
    parser.add_argument("--bird-eye-src-top-left", type=parse_ratio_point, default=BIRD_EYE_SRC_TOP_LEFT)
    parser.add_argument("--bird-eye-dst-margin", type=float, default=BIRD_EYE_DST_MARGIN_RATIO)
    parser.add_argument("--bird-eye-mask-source-polygon", action=argparse.BooleanOptionalAction, default=BIRD_EYE_MASK_SOURCE_POLYGON)
    parser.add_argument("--camera-index", type=int, default=CAMERA_INDEX)
    parser.add_argument("--camera-backend", choices=("dshow", "msmf", "any"), default=CAMERA_BACKEND)
    parser.add_argument("--camera-width", type=int, default=CAMERA_WIDTH)
    parser.add_argument("--camera-height", type=int, default=CAMERA_HEIGHT)
    parser.add_argument("--camera-fps", type=int, default=CAMERA_FPS)
    parser.add_argument("--arduino-port", default=ARDUINO_PORT)
    parser.add_argument("--no-arduino", action="store_true")
    parser.add_argument("--list-ports", action="store_true")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--capture-frame", action="store_true",
                        help="manual mode: press 'c' to start/stop 30 fps frame capture to captures/")
    parser.add_argument("--free-manual", action="store_true",
                        help="any mode: hold-to-drive (W/S/A/D) until you press 't' to start the mode")
    parser.add_argument("--rear-camera-index", type=int, default=PARKING_LOGIC_REAR_CAMERA_INDEX,
                        help="parking_logic: rear camera index (default from PARKING_LOGIC_REAR_CAMERA_INDEX)")
    parser.add_argument("--best-model", action="store_true",
                        help="parking_logic: use the slot model's bbox to build an infinite-lane "
                             "frame for the lane model (keypoints are not used)")
    parser.add_argument("--no-guide", action="store_true",
                        help="parking_logic: disable the SEARCH camera heading guide and drive "
                             "straight on PARKING_LOGIC_SEARCH_STEER only (front camera not opened)")
    parser.add_argument("--parallel-test", "--parallel_test", "--parrarel_test", "--parrarel-test",
                        dest="parallel_test", action="store_true",
                        help="parking_logic: park as usual, then record the LiDAR (left-side car "
                             "flanks marked) from the moment the exit starts until q")
    parser.add_argument("--parallel-only", "--parallel_only", dest="parallel_only", action="store_true",
                        help="parking_logic: skip the perpendicular parking; the car already stands at "
                             "the exit stop pose and 't' starts the parallel parking (LiDAR recorded)")
    parser.add_argument("--no-parallel", action="store_true",
                        help="parking_logic: stop after the perpendicular exit, no parallel parking")
    parser.add_argument("--lidar-record", action="store_true",
                        help="parking_logic: record raw LiDAR, scans, line segments, car faces and "
                             "top-down images to Log/lidar_<time>/")
    parser.add_argument("--drive-only", action="store_true",
                        help="parking_logic: never park - drive the SEARCH straight (same speed and "
                             "guide) and stop after --drive-only-s; turns on --lidar-record")
    parser.add_argument("--drive-only-s", type=float, default=PARKING_DRIVE_ONLY_MAX_S,
                        help="--drive-only: stop after this many seconds of driving (0 = never)")
    parser.add_argument("--log", action="store_true")
    parser.add_argument("--no-log", action="store_true")
    return parser


def build_preprocessor(args) -> LanePreprocessor:
    return LanePreprocessor(
        roi=ROICropConfig(
            enabled=args.roi,
            top_ratio=args.roi_top,
            bottom_ratio=args.roi_bottom,
            left_ratio=args.roi_left,
            right_ratio=args.roi_right,
        ),
        bird_eye=BirdEyeConfig(
            enabled=args.bird_eye,
            src_bottom_left=args.bird_eye_src_bottom_left,
            src_bottom_right=args.bird_eye_src_bottom_right,
            src_top_right=args.bird_eye_src_top_right,
            src_top_left=args.bird_eye_src_top_left,
            dst_margin_ratio=args.bird_eye_dst_margin,
            mask_source_polygon=args.bird_eye_mask_source_polygon,
        ),
    )


def _model_for_device(path: Path, device: str) -> Path:
    if not YOLO_AUTO_MODEL_FORMAT:
        return Path(path)
    return resolve_model_path(Path(path), device)


def build_lane_detector(args):
    from ctrl_zero.vision.yolo_lane import YOLOLaneConfig, YOLOLaneDetector
    from ctrl_zero.vision.cache import FrameSkippingLaneDetector

    yolo_classes = tuple(item.strip() for item in args.yolo_classes.split(",") if item.strip())
    detector = YOLOLaneDetector(
        YOLOLaneConfig(
            model_path=_model_for_device(args.yolo_model, args.device),
            device=args.device,
            half=args.half,
            image_size=args.yolo_imgsz,
            confidence=args.yolo_conf,
            iou=args.yolo_iou,
            class_names=yolo_classes,
            min_points_per_lane=args.yolo_min_points,
            min_valid_y_span_ratio=args.yolo_min_y_span,
            mask_sample_step_px=args.yolo_mask_step,
            skeleton_enabled=args.yolo_skeleton,
            skeleton_bridge_gap_px=args.yolo_bridge_gap,
            dashed_merge_max_x_gap_ratio=args.yolo_merge_gap_ratio,
            curve_fit_degree=args.yolo_curve_degree,
            solidify_step_px=args.yolo_solid_step,
            fit_outlier_rejection_px=args.yolo_fit_outlier_px,
            segmentation_mode=args.yolo_segmentation_mode,
            drivable_min_row_width_ratio=args.yolo_drivable_min_row_width,
            drivable_edge_percentile=args.yolo_drivable_edge_percentile,
            target_lane_pair=args.yolo_target_lane_pair,
            target_path_mode=args.yolo_target_path,
            lane_pair_select_y_ratio=args.yolo_pair_select_y,
            lane_pair_target_offset_ratio=args.yolo_pair_target_offset,
            default_lane_width_ratio=DEFAULT_LANE_WIDTH_RATIO,
            min_lane_width_ratio=MIN_LANE_WIDTH_RATIO,
            max_lane_width_ratio=MAX_LANE_WIDTH_RATIO,
            display_bird_eye_view=args.yolo_display_bird_eye,
            preprocessor=build_preprocessor(args),
        )
    )
    return FrameSkippingLaneDetector(detector, skip=args.yolo_frame_skip) if args.yolo_frame_skip > 1 else detector


def main() -> None:
    global _QUIT_KEY
    args = build_parser().parse_args()
    _QUIT_KEY = GlobalQuitKey()
    if _QUIT_KEY.start():
        print("q (어느 창에서든, 한글 상태여도) = 종료", flush=True)
    args.device = resolve_device(args.device)
    args.half = bool(YOLO_GPU_HALF and is_gpu(args.device))
    print(
        f"[YOLO] device={describe_device(args.device)} half={args.half} "
        f"model={_model_for_device(args.yolo_model, args.device).name}",
        flush=True,
    )
    if args.list_ports:
        print(format_serial_ports())
        return

    display_enabled = DISPLAY_ENABLED and not args.no_display
    motor_enabled = USE_ARDUINO and not args.no_arduino and args.mode != "vision"
    arduino_port = args.arduino_port
    if motor_enabled and arduino_port in (None, "", "auto"):
        arduino_port = "auto"

    # parking_sim is LiDAR-driven and skips YOLO.  It still opens the camera when
    # the heading guide is on (to steer straight off the left-half ROI); with the
    # guide off it is fully camera-less.
    parking_sim = args.mode == "parking_sim"
    parking_logic = args.mode == "parking_logic"
    parking_sim_guide = parking_sim and PARKING_SIM_USE_CAMERA_GUIDE
    # parking_logic --no-guide: SEARCH drives straight on PARKING_LOGIC_SEARCH_STEER
    # only; the front camera (used solely for that guide) is not opened.
    parking_logic_guide = parking_logic and not args.no_guide and not args.parallel_only
    # ``camera`` is the FRONT camera everywhere (parking_logic uses it for the
    # SEARCH vanishing-point guide); parking_logic additionally opens the REAR
    # camera for the line-follow reverse.
    camera = None if (
        (parking_sim and not parking_sim_guide) or (parking_logic and not parking_logic_guide)
    ) else CameraReader(
        CameraConfig(
            index=args.camera_index,
            backend=args.camera_backend,
            width=args.camera_width,
            height=args.camera_height,
            fps=args.camera_fps,
            fourcc=PARKING_CAMERA_FOURCC if parking_logic else "",
        )
    )
    rear_camera = CameraReader(
        CameraConfig(
            index=args.rear_camera_index,
            backend=args.camera_backend,
            width=args.camera_width,
            height=args.camera_height,
            fps=args.camera_fps,
            fourcc=PARKING_CAMERA_FOURCC,
        )
    ) if (parking_logic and not args.drive_only) else None   # --drive-only never uses it
    motor = ArduinoMotorController(
        ArduinoConfig(port=arduino_port, baudrate=ARDUINO_BAUDRATE, drive_max_pwm=DRIVE_MAX_PWM),
        dry_run=not motor_enabled,
    )
    controller = DriveController(
        DriveConfig(
            control_mode=CONTROL_MODE,
            min_speed=MIN_SPEED,
            max_speed=MAX_SPEED,
            contest_angle_weight=CONTEST_ANGLE_WEIGHT,
            contest_position_weight=CONTEST_POSITION_WEIGHT,
            contest_angle_norm_deg=CONTEST_STEERING_ANGLE_NORM_DEG,
            contest_steer_limit=CONTEST_STEER_LIMIT,
            contest_center_offset_norm=CONTEST_CENTER_OFFSET_NORM,
            min_confidence=MIN_LANE_CONFIDENCE_TO_DRIVE,
            max_steer=MAX_STEER,
            reverse_steer=REVERSE_STEER,
            max_hold_frames=MAX_HOLD_FRAMES,
            hold_decel_step=HOLD_DECEL_STEP,
        )
    )

    # parking_sim's guide steers on the vanishing point of the two fitted lines —
    # no model inference — so parking_sim never needs YOLO loaded.
    lane_detector = (
        None if (parking_sim or args.mode == "manual" or (parking_logic and args.parallel_only))
        else build_lane_detector(args)
    )
    lidar_config = LidarConfig(
        port=LIDAR_PORT,
        front_min_ros_deg=OBSTACLE_LIDAR_MIN_ROS_DEG,
        front_max_ros_deg=OBSTACLE_LIDAR_MAX_ROS_DEG,
        raw_angle_for_ros_zero_deg=LIDAR_RAW_ANGLE_FOR_ROS_ZERO_DEG,
        stop_distance_mm=LIDAR_STOP_DISTANCE_MM,
        slow_distance_mm=LIDAR_SLOW_DISTANCE_MM,
        min_speed_scale=LIDAR_MIN_SPEED_SCALE,
    )
    # --lidar-record / --drive-only (parking_logic): record what the LiDAR sees.
    parallel_test = parking_logic and args.parallel_test and not args.drive_only
    parallel_only = bool(parking_logic and args.parallel_only and not args.drive_only)
    lidar_record = parking_logic and (args.lidar_record or args.drive_only or args.parallel_test
                                      or parallel_only)
    if (args.lidar_record or args.drive_only or args.parallel_test or args.parallel_only) and not parking_logic:
        print("--lidar-record / --drive-only are --mode parking_logic options; ignored.")
    if lidar_record and not USE_LIDAR:
        print("WARNING: --lidar-record needs USE_LIDAR = True; nothing will be recorded.")
        lidar_record = False
    lidar = ((RecordingLidarReader if lidar_record else LidarReader)(lidar_config)
             if USE_LIDAR else None)
    lidar_recorder = LidarRunRecorder(RecorderConfig(
        root_dir=LOG_DIR,
        shape=ShapeConfig(
            raw_angle_for_ros_zero_deg=PARKING_LIDAR_RAW_ANGLE_FOR_ROS_ZERO_DEG,
            min_valid_mm=PARKING_LIDAR_MIN_VALID_MM,
            face_side="left" if (parallel_test or parallel_only) else "right",
            face_sector_ros_deg=(PARKING_PARALLEL_TEST_FACE_SECTOR_ROS_DEG if (parallel_test or parallel_only)
                                 else PARKING_RECORD_FACE_SECTOR_ROS_DEG),
            face_min_len_m=(PARKING_PARALLEL_TEST_FACE_LEN_M if (parallel_test or parallel_only)
                            else PARKING_RECORD_FACE_LEN_M)[0],
            face_max_len_m=(PARKING_PARALLEL_TEST_FACE_LEN_M if (parallel_test or parallel_only)
                            else PARKING_RECORD_FACE_LEN_M)[1],
            face_max_tilt_deg=PARKING_RECORD_FACE_MAX_TILT_DEG,
            wedge_sector_ros_deg=PARKING_LOGIC_SEARCH_SECTOR_ROS_DEG,
            wedge_detect_mm=PARKING_SEARCH_DETECT_MM,
        ),
        view=TopDownView(lidar_behind_front_m=PARKING_LIDAR_BEHIND_FRONT_M),
        png_every=PARKING_RECORD_PNG_EVERY,
        pwm_to_mps=parking_pwm_to_mps,
        meta=dict(mode=args.mode, parallel_test=bool(parallel_test), parallel_only=parallel_only,
                  drive_only=bool(args.drive_only), drive_only_s=args.drive_only_s,
                  search_speed=PARKING_LOGIC_FORWARD_SPEED, search_steer_trim=PARKING_LOGIC_SEARCH_STEER,
                  guide=(PARKING_GUIDE_METHOD if parking_logic_guide else "off"),
                  speed_mps_at_255=PARKING_SPEED_MPS_AT_255, pwm_deadband=PARKING_PWM_DEADBAND,
                  lidar_port=LIDAR_PORT, lidar_behind_front_m=PARKING_LIDAR_BEHIND_FRONT_M),
    )) if lidar_record else None
    last_obstacle = ObstacleDecision.clear() if USE_LIDAR else None
    last_lidar_scan = None
    obstacle_mission = ContestObstacleMission(
        ContestObstacleMissionConfig(
            enabled=OBSTACLE_MISSION_ENABLED,
            use_lidar=USE_LIDAR,
            camera_trigger_far_y_ratio=OBSTACLE_CAMERA_TRIGGER_FAR_Y_RATIO,
            raw_angle_for_ros_zero_deg=LIDAR_RAW_ANGLE_FOR_ROS_ZERO_DEG,
            lidar_obstacle_distance_mm=OBSTACLE_DISTANCE_MM,
            trigger_frames=OBSTACLE_TRIGGER_FRAMES,
            cruise_speed=MAX_SPEED,
            lane2_shift_steer=OBSTACLE_LANE2_SHIFT_STEER,
            lane1_shift_steer=OBSTACLE_LANE1_SHIFT_STEER,
            shift_out_duration_s=OBSTACLE_SHIFT_OUT_SECONDS,
            shift_out_steer_weight=OBSTACLE_SHIFT_OUT_STEER_WEIGHT,
            retrigger_cooldown_s=OBSTACLE_RETRIGGER_COOLDOWN_SECONDS,
            lidar_min_ros_deg=OBSTACLE_LIDAR_MIN_ROS_DEG,
            lidar_max_ros_deg=OBSTACLE_LIDAR_MAX_ROS_DEG,
            automatic=OBSTACLE_AUTOMATIC,
            auto_lookahead_ratio=OBSTACLE_AUTO_LOOKAHEAD_RATIO,
            auto_center_tolerance_norm=OBSTACLE_AUTO_CENTER_TOLERANCE,
            auto_settle_frames=OBSTACLE_AUTO_SETTLE_FRAMES,
            auto_min_shift_s=OBSTACLE_AUTO_MIN_SHIFT_SECONDS,
            auto_max_shift_s=OBSTACLE_AUTO_MAX_SHIFT_SECONDS,
            auto_lane_lock_s=OBSTACLE_AUTO_LANE_LOCK_SECONDS,
        )
    )
    parking_sim_mission = build_timed_parking_mission()
    # Exit straight ended by the front camera needs the front camera object.
    exit_camera_stop = bool(parking_logic and EXIT_STRAIGHT_CAMERA_STOP and camera is not None
                            and not args.drive_only)
    parking_logic_mission = build_parking_logic_mission(
        args.drive_only_s if (parking_logic and args.drive_only) else None,
        exit_camera_stop=exit_camera_stop,
    )
    # Closed-loop LINE_FOLLOW pipeline frames so far; drives the staged stop
    # arming (counted per processed frame, immune to model-loading stalls).
    line_follow_ctrl_frames = 0
    logger = DriveLogger(
        LogConfig(
            enabled=(LOG_ENABLED or args.log) and not args.no_log,
            directory=LOG_DIR,
            save_every_n_frames=SAVE_EVERY_N_FRAMES,
        )
    )

    manual_steer = 0
    manual_steer_until = 0.0
    manual_speed = 0
    frame_count = 0
    fps = 0.0
    last_time = time.perf_counter()
    drive_started = not motor_enabled
    prev_obstacle_detected = False
    traffic_latch = TrafficLightLatch(green_cooldown_s=TRAFFIC_LIGHT_GREEN_COOLDOWN_SECONDS)

    # --free-manual: hold-to-drive (W/S/A/D) while waiting, until 't' starts the
    # mode. (manual mode is already hold-to-drive, so it needs no extra listener.)
    free_input = None
    if args.free_manual and args.mode != "manual":
        free_input = ManualInput()
        free_input.start()

    try:
        motor.open()
        if camera is not None:
            camera.open()
        if rear_camera is not None:
            try:
                rear_camera.open()
            except RuntimeError as exc:
                # The current parking_logic sequence only shows the rear camera
                # (LINE_FOLLOW is never active), so a rear camera that is missing
                # or not enumerated yet must not stop the whole run.
                print(f"WARNING: rear camera unavailable, continuing without it: {exc}", flush=True)
                rear_camera = None
        if lidar is not None:
            lidar.open()
        if lidar_recorder is not None and not parallel_test:
            lidar_recorder.open()   # --parallel-test opens it when the exit starts
        logger.open()

        print("Keys: q quit, t start/resume, space stop + manual, +/- max speed, l toggle log.")
        print("Manual driving (space or --mode manual): w/s speed, a/d steer pulse, c center steer.")
        if free_input is not None:
            print("--free-manual: hold W/S/A/D to drive now; press 't' to start the mode.")
        print(f"Runtime: mode={args.mode}, backend={args.backend}, motor={'on' if motor_enabled else 'dry'}")
        if args.mode == "parking_sim":
            print(
                "Parking_sim mode: timed two-arc perpendicular parking "
                f"(all start markers: approach {PARKING_SIM_APPROACH_S}s, "
                f"swing {PARKING_SIM_SWING_S}s, arc {PARKING_SIM_ARC_S}s, "
                f"parked pause {PARKING_SIM_PARKED_PAUSE_S}s, "
                f"exit approach {PARKING_SIM_EXIT_APPROACH_S}s, "
                f"exit arc {PARKING_SIM_EXIT_ARC_S}s)."
            )
            _t = parking_sim_mount_timing()
            print(
                f"LiDAR mount: {PARKING_LIDAR_BEHIND_FRONT_M:.2f} m behind front bumper "
                f"(raw0={PARKING_LIDAR_RAW_ANGLE_FOR_ROS_ZERO_DEG:.0f}) -> "
                f"approach {PARKING_SIM_APPROACH_S}s => {_t['approach_s']:.2f}s, "
                f"straight-back extra after sides {_t['side_extra_back_s']:.2f}s"
            )
            if lidar is None:
                print("WARNING: USE_LIDAR is False; parking_sim has no sensor input and cannot work.")
        if motor_enabled:
            print("Drive is waiting. Press t/T to start motor output.")

        if parking_sim:
            # LiDAR-driven parking.  During the first straight (SEARCH/APPROACH)
            # an optional camera guide steers: the left ROI is kept (rest blacked),
            # horizontal white paint is ERASED, broken dashes are extended, and the
            # UNCHANGED YOLO lane model runs on that frame; its driving-area
            # heading/offset produce the steer.  Other phases use mission steering.
            guide_line_cfg = build_parking_guide_line_config()
            right_guide = build_front_guide()  # lane_pair / right_line 전방 가이드
            phase_logger = ParkingPhaseLogger("parking_sim")
            while True:
                frame_count += 1
                frame = None
                if camera is not None:
                    ret, frame = camera.read()
                    if not ret:
                        frame = None
                if lidar is not None and frame_count % max(LIDAR_POLL_EVERY_N_FRAMES, 1) == 0:
                    try:
                        last_lidar_scan = lidar.read_scan()
                    except Exception as exc:  # pragma: no cover - hardware dependent
                        print(f"LiDAR read failed: {exc}")
                        last_lidar_scan = None
                if drive_started:
                    parking_command = parking_sim_mission.step(last_lidar_scan)
                    command = parking_command or DriveCommand(steer=0, speed=0, reason="parking_sim_idle")
                elif free_input is not None:
                    command = _free_manual_command(free_input)
                else:
                    command = DriveCommand(steer=0, speed=0, reason="waiting_for_start")

                # Guide pipeline runs every frame for inspection (prep + model);
                # its steer is APPLIED only while driving the initial straight.
                guide_vis = frame
                guide_active = (
                    drive_started and parking_sim_mission.in_initial_straight
                )
                guide_steer = None
                vp_err = None
                right_shown = False
                if frame is not None and right_guide is not None:
                    # lane_pair(좌우 선 1개씩 -> 가운데) 또는 right_line 가이드 (예전 왼쪽 2선 소실점 대신)
                    command, rres = apply_right_line_guide(right_guide, frame, command, guide_active)
                    if display_enabled and RIGHT_GUIDE_DEBUG_DRAW:
                        show_right_line_guide(rres, "parking_guide", parking_sim_mission.state.name, command)
                        right_shown = True
                    guide_vis = None  # 아래 기존(left_vp) HUD 창은 건너뜀
                elif frame is not None:
                    model_frame, guide_vis, n_dashes, guide_lines, _hy = prepare_parking_line_frame(
                        frame, guide_line_cfg
                    )
                    # Vanishing-point hold: parallel to the two lines <=> their
                    # image intersection sits at the frame centre x.  Position-
                    # independent, so no reference calibration is needed.
                    vp = vanishing_point(guide_lines)
                    cx = frame.shape[1] / 2.0
                    if vp is not None:
                        vp_err = (vp[0] - cx) / cx
                        guide_steer = int(
                            clamp(PARKING_GUIDE_VP_GAIN * vp_err,
                                  -PARKING_GUIDE_STEER_LIMIT, PARKING_GUIDE_STEER_LIMIT)
                        )
                        cv2.line(guide_vis, (int(cx), 0), (int(cx), 40), (200, 200, 200), 1)
                        vx = int(clamp(vp[0], 0, frame.shape[1] - 1))
                        cv2.circle(guide_vis, (vx, max(0, min(int(vp[1]), 40))), 6, (0, 255, 255), -1)
                    if guide_active and guide_steer is not None and command.speed != 0:
                        command = DriveCommand(
                            steer=guide_steer, speed=command.speed,
                            reason=command.reason + "+guide",
                        )
                    if display_enabled:
                        cv2.imshow("parking_guide model input", model_frame)

                motor.send(command.steer, command.speed if motor_enabled else 0)
                if drive_started:
                    phase_logger.update(parking_sim_mission.state, command, frame_count)
                if frame_count % PRINT_EVERY_N_FRAMES == 0:
                    print(
                        f"frame={frame_count} "
                        f"phase={parking_phase_label(parking_sim_mission.state) if drive_started else 'waiting'} "
                        f"steer={command.steer:+d} "
                        f"speed={command.speed:+d} reason={command.reason}",
                        flush=True,
                    )

                key = read_console_key()
                if display_enabled and guide_vis is not None:
                    applied = "+guide" in command.reason
                    hud = (
                        f"phase={parking_sim_mission.state.name}  "
                        f"vp_err={'--' if vp_err is None else f'{vp_err:+.3f}'}  "
                        f"guide={'--' if guide_steer is None else f'{guide_steer:+d}'}  "
                        f"applied={command.steer:+d} spd={command.speed:+d}  "
                        f"{'GUIDE->STEER' if applied else ('guide idle' if guide_active else 'guide off')}"
                    )
                    y = guide_vis.shape[0] - 44
                    cv2.putText(guide_vis, hud, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(guide_vis, hud, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (0, 255, 0) if applied else (255, 255, 0), 1, cv2.LINE_AA)
                    cv2.imshow("parking_guide", guide_vis)
                    k2 = cv2.waitKey(1) & 0xFF
                    if key == -1:
                        key = k2
                elif right_shown:
                    k2 = cv2.waitKey(1) & 0xFF
                    if key == -1:
                        key = k2
                if key == ord("q"):
                    break
                if key == ord(" "):
                    drive_started = False
                    motor.stop()
                    print("Stopped. Press t/T to restart.")
                elif motor_enabled and not drive_started and is_start_key(key):
                    drive_started = True
                    print("Drive started.")
                if camera is None:
                    time.sleep(0.02)
            return

        if parking_logic:
            # Vertical parking: the FSM (ctrl_zero/parking_logic.py) drives the timed
            # phases; the front lane guide steers only SEARCH/FORWARD_AFTER_DETECT.
            # The rear-camera LINE_FOLLOW pipeline below is kept but never active.
            line_cfg = build_parking_line_config()
            guide_line_cfg = build_parking_logic_guide_line_config()
            right_guide = build_front_guide()  # lane_pair / right_line 전방 가이드
            last_guide_steer = None     # for the short-dropout hold
            last_guide_s = 0.0
            slot_detector = None
            if args.best_model:
                print("--best-model: slot bbox -> infinite-lane frame -> lane model "
                      f"({PARKING_LOGIC_BEST_MODEL_PATH})")
                slot_detector = ParkingSlotDetector(
                    _model_for_device(PARKING_LOGIC_BEST_MODEL_PATH, args.device),
                    device=args.device,
                    half=args.half,
                    image_size=args.yolo_imgsz,
                    confidence=PARKING_LOGIC_BEST_CONF,
                    iou=args.yolo_iou,
                )
            _p = parking_logic_plan()
            print(
                "Parking_logic (vertical): first car -> straight "
                f"{PARKING_LOGIC_STOP_AFTER_DETECT_M:.2f} m ({_p['forward_after_detect_s']:.2f}s) "
                f"-> stop {PARKING_LOGIC_STOP_PAUSE_S:.1f}s -> right reverse "
                f"steer {PARKING_LOGIC_ARC_STEER:+d} {PARKING_LOGIC_ARC_BACK_M:.2f} m "
                f"({_p['arc_back_s']:.2f}s, ~{_p['arc_deg']:.0f} deg, R={_p['radius_m']:.2f} m) "
                "-> straight reverse "
                + ("(LiDAR lateral, " if PARKING_LOGIC_STRAIGHT_BACK_FROM_LIDAR else "(")
                + f"fallback {PARKING_LOGIC_STRAIGHT_BACK_M:.2f} m) "
                f"-> hold {PARK_HOLD_SEC:.1f}s -> exit approach {PARKING_LOGIC_EXIT_APPROACH_M:.2f} m "
                f"({_p['exit_approach_s']:.2f}s) -> exit right steer {EXIT_RIGHT_STEER:+d} "
                f"{EXIT_RIGHT_DIST:.2f} m ({_p['exit_right_s']:.2f}s) -> exit straight "
                f"{EXIT_STRAIGHT_DIST:.2f} m ({_p['exit_straight_s']:.2f}s) -> "
                + ("auto lane driving." if EXIT_RESUME_AUTO else "stop.")
            )
            resume_auto = False
            print(
                "SEARCH heading guide: "
                + ((f"ON (front camera, {PARKING_GUIDE_METHOD})" if PARKING_GUIDE_METHOD != "left_vp"
                     else "ON (front camera vanishing point)") if parking_logic_guide else "OFF")
                + f", search steer trim {PARKING_LOGIC_SEARCH_STEER:+d}"
            )
            if args.drive_only:
                limit = (f"{args.drive_only_s:.0f}s 후 자동 정지" if args.drive_only_s > 0
                         else "자동 정지 없음")
                print(f"--drive-only: 주차하지 않고 탐색 직진만 합니다 ({limit}). "
                      "스페이스 = 정지, q = 종료+기록 저장.", flush=True)
            drive_only_end_logged = False
            # Parallel-bay parking: runs after the perpendicular exit has stopped, or from
            # the start with --parallel-only (car already standing at that stop pose).
            parallel_mission = build_parallel_parking_mission()
            parallel_wanted = bool(PARALLEL_PARKING_ENABLED and not args.no_parallel
                                   and not args.drive_only and lidar is not None)
            parallel_active = bool(parallel_only and parallel_wanted)
            parallel_phase_logger = ParkingPhaseLogger("parking_parallel")
            parallel_arc_logged = False
            parallel_rear_logged = False
            # Record the first straight whenever a LiDAR recording was asked for.
            front_guide_log = FrontGuideLog(LOG_DIR) if (lidar_record and parking_logic_guide) else None
            if parallel_only and not parallel_wanted:
                print("--parallel-only: 평행주차를 실행할 수 없습니다 (PARALLEL_PARKING_ENABLED / LiDAR 확인).",
                      flush=True)
            if parallel_wanted:
                _pc = parallel_mission.config
                _pp = parallel_parking_plan()
                print(
                    f"Parking_parallel ({_pp['entry_deg']:.0f} -> {_pp['final_deg']:.1f} deg, "
                    f"R={PARALLEL_TURN_RADIUS_M:.2f} m): "
                    f"straight reverse until the left car's front corner is at {_pp['corner_x_m']:+.2f} m "
                    f"(give up after {PARALLEL_BACK_SEARCH_MAX_M:.1f} m) -> left-lock reverse "
                    f"{_pp['arc_m']:.2f} m ({_pp['arc_m'] / _pc.arc_mps:.1f}s) -> straight reverse "
                    f"{_pp['straight_m']:.2f} m ({_pp['straight_m'] / _pc.back_mps:.1f}s"
                    + (", +-lateral" if PARALLEL_ARC_FROM_LATERAL else "") + ") "
                    + (f"-> right-lock reverse {_pp['align_m']:.2f} m ({_pp['align_m'] / _pc.arc_mps:.1f}s) "
                       if _pp["align_m"] > 0 else "")
                    + f"-> hold {PARALLEL_HOLD_SEC:.0f}s -> retrace the entry forward -> straight "
                    f"{PARALLEL_EXIT_STRAIGHT_M:.1f} m."
                    + (f"  rear stop {PARALLEL_REAR_STOP_MM:.0f} mm." if PARALLEL_REAR_STOP_MM > 0 else "")
                    + ("  [--parallel-only: 't' 로 바로 시작]" if parallel_only else ""),
                    flush=True,
                )
            # Rear-camera two-line guide: steers EXIT_STRAIGHT (exit_camera_stop) and is
            # shown/logged by --parallel-test from the moment the exit starts.
            rear_guide = (build_rear_lane_pair_guide()
                          if (rear_camera is not None and (REAR_GUIDE_ENABLED or parallel_test)) else None)
            rear_guide_file = None
            rear_guide_n = 0
            exit_stop_cfg = replace(
                line_cfg,
                horizontal_min_dev_deg=EXIT_STOP_LINE_MIN_DEV_DEG,
                horizontal_min_len_frac=EXIT_STOP_LINE_MIN_LEN_FRAC,
                horizontal_max_y_ratio=EXIT_STOP_FAR_Y_MAX,
            )
            exit_stop_hits = 0
            exit_last_far = None      # last far_y seen in EXIT_STRAIGHT
            exit_straight_prev = False
            exit_stop_n = 0
            if exit_camera_stop:
                print(f"출차 직진: 후방카메라 선 조향 + 전방카메라 가로선 정지 "
                      f"(far_y >= {EXIT_STOP_FAR_Y_RATIO:.2f}, 못 보면 {EXIT_STRAIGHT_MAX_DIST:.1f} m 에서 정지).",
                      flush=True)
            phase_logger = ParkingPhaseLogger("parking_logic")
            straight_plan_logged = False
            while True:
                frame_count += 1
                front_frame = None
                rear_frame = None
                if camera is not None:
                    ret, front_frame = camera.read()
                    if not ret:
                        front_frame = None
                if rear_camera is not None and rear_camera.capture is not None:
                    ret_r, rear_frame = rear_camera.read()
                    if not ret_r:
                        rear_frame = None
                if lidar is not None and frame_count % max(LIDAR_POLL_EVERY_N_FRAMES, 1) == 0:
                    try:
                        last_lidar_scan = lidar.read_scan()
                    except Exception as exc:  # pragma: no cover - hardware dependent
                        print(f"LiDAR read failed: {exc}")
                        last_lidar_scan = None

                if drive_started:
                    parking_command = (parallel_mission if parallel_active
                                       else parking_logic_mission).step(last_lidar_scan)
                    command = parking_command or DriveCommand(steer=0, speed=0, reason="parking_logic_idle")
                elif free_input is not None:
                    command = _free_manual_command(free_input)
                else:
                    command = DriveCommand(steer=0, speed=0, reason="waiting_for_start")

                # SEARCH (+ FORWARD_AFTER_DETECT when PARKING_LOGIC_GUIDE_IN_FORWARD):
                # FRONT camera guide (PARKING_GUIDE_METHOD) holds the heading straight.
                guide_phase = (not parallel_active) and (parking_logic_mission.in_initial_straight or (
                    PARKING_LOGIC_GUIDE_IN_FORWARD
                    and parking_logic_mission.state.name == "FORWARD_AFTER_DETECT"
                ))
                if (parking_logic_guide and right_guide is not None
                        and front_frame is not None and (guide_phase or not drive_started)):
                    # lane_pair(좌우 선 1개씩 -> 가운데) 또는 right_line 가이드 (예전 왼쪽 2선 소실점 대신).
                    # 유지(hold)/필터는 가이드 안에서 처리, 기존처럼 SEARCH_STEER 트림을 더한다.
                    # 감속(lost)은 SEARCH 에서만. FORWARD_AFTER_DETECT 는 시간으로 거리를 재므로
                    # 속도를 유지하고, 선을 못 보면 SEARCH_STEER 로 직진한다.
                    command, rres = apply_right_line_guide(
                        right_guide, front_frame, command,
                        drive_started and guide_phase, trim=PARKING_LOGIC_SEARCH_STEER,
                        allow_slow=parking_logic_mission.in_initial_straight,
                    )
                    if front_guide_log is not None and drive_started and guide_phase:
                        front_guide_log.log(front_frame, rres, command,
                                            parking_logic_mission.state.name, frame_count)
                    if display_enabled and RIGHT_GUIDE_DEBUG_DRAW:
                        show_right_line_guide(rres, "parking_logic guide",
                                              parking_logic_mission.state.name, command)
                elif front_frame is not None and (guide_phase or not drive_started):
                    _gm, guide_vis, _gd, guide_lines, _hy = prepare_parking_line_frame(
                        front_frame, guide_line_cfg
                    )
                    vp = vanishing_point(guide_lines)
                    cx = front_frame.shape[1] / 2.0
                    guide_steer = None
                    vp_err = None
                    if vp is not None:
                        vp_err = (vp[0] - cx) / cx
                        guide_steer = int(
                            clamp(PARKING_LOGIC_GUIDE_VP_GAIN * vp_err,
                                  -PARKING_LOGIC_GUIDE_STEER_LIMIT,
                                  PARKING_LOGIC_GUIDE_STEER_LIMIT)
                        ) + PARKING_LOGIC_SEARCH_STEER
                        cv2.line(guide_vis, (int(cx), 0), (int(cx), 40), (200, 200, 200), 1)
                        vx = int(clamp(vp[0], 0, front_frame.shape[1] - 1))
                        cv2.circle(guide_vis, (vx, max(0, min(int(vp[1]), 40))), 6, (0, 255, 255), -1)
                    # Short dropout of the two lines: keep the last guide steer for
                    # PARKING_LOGIC_GUIDE_HOLD_S instead of snapping back to the trim.
                    now_g = time.monotonic()
                    guide_tag = "+guide"
                    if guide_steer is not None:
                        last_guide_steer, last_guide_s = guide_steer, now_g
                    elif (last_guide_steer is not None and PARKING_LOGIC_GUIDE_HOLD_S > 0
                          and now_g - last_guide_s <= PARKING_LOGIC_GUIDE_HOLD_S):
                        guide_steer = last_guide_steer
                        guide_tag = "+guide_hold"
                    if (
                        drive_started
                        and guide_phase
                        and guide_steer is not None
                        and command.speed != 0
                    ):
                        command = DriveCommand(
                            steer=guide_steer, speed=command.speed,
                            reason=command.reason + guide_tag,
                        )
                    if display_enabled:
                        applied = "+guide" in command.reason
                        hud = (
                            f"phase={parking_logic_mission.state.name}  "
                            f"lines={len(guide_lines)} "
                            f"{'HOLD ' if guide_tag == '+guide_hold' else ''}"
                            f"vp_err={'--' if vp_err is None else f'{vp_err:+.3f}'}  "
                            f"guide={'--' if guide_steer is None else f'{guide_steer:+d}'}  "
                            f"applied={command.steer:+d} spd={command.speed:+d}  "
                            f"{'GUIDE->STEER' if applied else 'guide idle'}"
                        )
                        y = guide_vis.shape[0] - 12
                        cv2.putText(guide_vis, hud, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                        cv2.putText(guide_vis, hud, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                    (0, 255, 0) if applied else (255, 255, 0), 1, cv2.LINE_AA)
                        cv2.imshow("parking_logic guide", guide_vis)

                # LINE_FOLLOW: REAR camera bay lines -> model -> reverse steering.
                # Skipped during LINE_FOLLOW's open-loop opening (plain straight
                # reverse) — no slot model, no lane model, no Hough.
                if not parking_logic_mission.in_line_follow:
                    line_follow_ctrl_frames = 0  # fresh arming on every (re)entry
                line_vis = rear_frame
                if (
                    rear_frame is not None
                    and drive_started
                    and parking_logic_mission.line_follow_camera_active
                ):
                    # The slot model supplies the bbox (where to look); the bay's
                    # side lines are repainted spanning the whole frame — a lane
                    # that never ends — so the fit stays well conditioned even
                    # when the bay-end line covers the drivable area.  Without
                    # --best-model the same preparation runs over the full frame.
                    bbox = None
                    if slot_detector is not None:
                        det = best_slot(slot_detector.detect(rear_frame), rear_frame.shape[1])
                        bbox = det.bbox if det is not None else None

                    # Staged arming of the stop, counted in PIPELINE FRAMES, not
                    # wall time: model loading blocks the first frame for seconds
                    # while the car sits still (Arduino failsafe), and a wall-clock
                    # timer would burn its whole budget during that stall.  A frame
                    # counter only advances when the pipeline actually ran, so the
                    # car really gets STOP_ARM_FRAMES frames of disarmed reversing.
                    line_follow_ctrl_frames += 1
                    stop_armed = line_follow_ctrl_frames > PARKING_LOGIC_STOP_ARM_FRAMES
                    far_y_cap = PARKING_LINE_HORIZONTAL_MAX_Y_RATIO if stop_armed else 0.0
                    stop_ratio = PARKING_LOGIC_STOP_FAR_Y_RATIO if stop_armed else 0.0
                    frame_cfg = replace(line_cfg, horizontal_max_y_ratio=far_y_cap)

                    model_frame, line_vis, n_dashes, h_far_y = prepare_infinite_lane_frame(
                        rear_frame, bbox, frame_cfg
                    )
                    if bbox is not None:
                        bx1, by1, bx2, by2 = (int(v) for v in bbox)
                        cv2.rectangle(line_vis, (bx1, by1), (bx2, by2), (255, 200, 0), 2)
                    lane = lane_detector.detect(model_frame)
                    heading = lane.heading_deg if lane.heading_deg is not None else 0.0
                    offset = lane.offset_norm if lane.offset_norm is not None else 0.0
                    line_conf = lane.confidence
                    line_ok = n_dashes > 0 and lane.confidence > 0.0
                    raw_steer = PARKING_LOGIC_REVERSE_STEER_SIGN * (
                        PARKING_LOGIC_HEADING_GAIN * heading
                        + PARKING_LOGIC_OFFSET_GAIN * offset
                    )
                    line_steer = int(clamp(raw_steer, -PARKING_LOGIC_STEER_LIMIT, PARKING_LOGIC_STEER_LIMIT))
                    if PARKING_LOGIC_LOG_FOLLOW:
                        print(f"[parking_logic][follow] heading_deg={heading:+.2f} "
                              f"offset_norm={offset:+.3f} steer={line_steer:+d}", flush=True)

                    # Bay-end trigger: the white horizontal line has risen past the
                    # far_y threshold -> end camera steering before the lines leave
                    # the view and the model heading turns to noise.  The mission
                    # then backs straight for final_back_s, pauses, and exits.
                    bay_end = (
                        stop_armed
                        and h_far_y is not None
                        and h_far_y >= stop_ratio
                    )
                    if bay_end and parking_logic_mission.stop_line_follow():
                        print(f"[parking_logic] bay-end line far_y={h_far_y:.2f} "
                              "-> stop", flush=True)
                    elif (
                        drive_started
                        and parking_logic_mission.in_line_follow
                        and line_ok
                        and command.speed != 0
                    ):
                        command = DriveCommand(
                            steer=line_steer, speed=command.speed,
                            reason=command.reason + "+line",
                        )
                    if display_enabled and line_vis is not None:
                        applied = "+line" in command.reason
                        hud = (
                            f"phase={parking_logic_mission.state.name}  "
                            f"lanes={n_dashes} "
                            f"conf={line_conf:.2f} head={heading:+.1f} off={offset:+.2f} "
                            f"hFarY={'--' if h_far_y is None else f'{h_far_y:.2f}'}/{stop_ratio:.2f} "
                            f"{'ARMED' if stop_armed else f'stop off {line_follow_ctrl_frames}/{PARKING_LOGIC_STOP_ARM_FRAMES}f'} "
                            f"line_steer={line_steer:+d} | applied={command.steer:+d} spd={command.speed:+d} "
                            f"{'LINE->STEER' if applied else 'line idle'}"
                        )
                        y = line_vis.shape[0] - 12
                        cv2.putText(line_vis, hud, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                        cv2.putText(line_vis, hud, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                    (0, 255, 0) if applied else (255, 255, 0), 1, cv2.LINE_AA)
                        cv2.imshow("parking_logic", line_vis)
                        cv2.imshow("parking_logic model input", model_frame)
                        # What the LANE model made of the frame.
                        cv2.imshow("parking_logic lane result", lane.annotated)

                if (PARKING_LOGIC_LOG_FOLLOW and drive_started
                        and parking_logic_mission.state.name in ("ARC_BACK", "STRAIGHT_BACK")):
                    print(f"[parking_logic][follow] {parking_logic_mission.state.name} "
                          f"t={parking_logic_mission._elapsed:.2f}s "
                          f"steer={command.steer:+d} speed={command.speed:+d}", flush=True)
                # --- EXIT_STRAIGHT: rear camera steers, front camera stops ---------------
                exit_straight_active = bool(exit_camera_stop and drive_started
                                            and parking_logic_mission.in_exit_straight)
                if exit_straight_active and not exit_straight_prev and rear_guide is not None:
                    # Entering the straight: drop everything the guide learned while the car
                    # was turning (lane width / vanishing point from lines that were not lanes).
                    rear_guide.reset()
                exit_straight_prev = exit_straight_active
                rear_res = None
                if rear_guide is not None and rear_frame is not None and (
                    (exit_straight_active and REAR_GUIDE_ENABLED)
                    or ((parallel_test or parallel_active) and lidar_recorder is not None
                        and lidar_recorder.dir is not None)
                ):
                    rear_res = rear_guide.update(rear_frame, draw=True)
                if exit_straight_active:
                    if (REAR_GUIDE_ENABLED and rear_res is not None and rear_res.heading is not None
                            and rear_res.right is not None and rear_res.state in ("both", "right_only")):
                        # Direction comes from the image-right line alone (the parallel-bay
                        # line): where it meets the horizon is the vanishing point.
                        _h = rear_frame.shape[0]
                        _w = rear_frame.shape[1]
                        _yh = REAR_GUIDE_HORIZON_Y_RATIO * _h
                        _rhead = (rear_res.right[0] * _yh + rear_res.right[1] - _w / 2.0) / (_w / 2.0)
                        _rlat = (rear_res.lateral or 0.0) if (
                            REAR_GUIDE_USE_LATERAL and rear_res.state == "both") else 0.0
                        _raw = (REAR_GUIDE_LAT_SIGN * LANE_GUIDE_K_LAT * _rlat
                                + REAR_GUIDE_HEAD_SIGN * LANE_GUIDE_K_HEAD * _rhead)
                        _g = int(clamp(round(_raw), -REAR_GUIDE_STEER_LIMIT, REAR_GUIDE_STEER_LIMIT))
                        command = DriveCommand(
                            steer=int(clamp(_g + PARKING_LOGIC_EXIT_STRAIGHT_STEER, -100, 100)),
                            speed=command.speed, reason=command.reason + f"+rear_{rear_res.state}",
                        )
                    if display_enabled and rear_res is not None and rear_res.debug is not None \
                            and not parallel_test:
                        cv2.imshow("rear lane guide", rear_res.debug)
                    if front_frame is not None:
                        _fdbg = front_frame.copy() if display_enabled else None
                        _far = _scan_far_y(front_frame, exit_stop_cfg, _fdbg)
                        exit_stop_n += 1
                        _passed = (_far is None and exit_last_far is not None
                                   and exit_last_far >= EXIT_STOP_FAR_Y_RATIO - EXIT_STOP_PASSED_MARGIN)
                        if _far is not None and _far >= EXIT_STOP_FAR_Y_RATIO:
                            exit_stop_hits += 1
                        elif _passed:
                            exit_stop_hits = EXIT_STOP_CONFIRM_FRAMES   # slid out under the view
                        else:
                            exit_stop_hits = 0
                        if _far is not None:
                            exit_last_far = _far
                        if exit_stop_n % 10 == 1:
                            print(f"[exit-straight] front far_y={'--' if _far is None else f'{_far:.2f}'}"
                                  f"/{EXIT_STOP_FAR_Y_RATIO:.2f}  rear="
                                  f"{'--' if rear_res is None else rear_res.state}  steer={command.steer:+d}",
                                  flush=True)
                        if _fdbg is not None:
                            _ty = int(EXIT_STOP_FAR_Y_RATIO * _fdbg.shape[0])
                            cv2.line(_fdbg, (0, _ty), (_fdbg.shape[1] - 1, _ty), (0, 255, 255), 1)
                            cv2.putText(_fdbg, f"far_y={'--' if _far is None else f'{_far:.2f}'} "
                                        f"stop>={EXIT_STOP_FAR_Y_RATIO:.2f} hits={exit_stop_hits}",
                                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                            cv2.imshow("exit stop line (front)", _fdbg)
                        if (exit_stop_hits >= EXIT_STOP_CONFIRM_FRAMES
                                and parking_logic_mission.stop_exit_straight()):
                            print("[exit-straight] 전방 가로선 "
                                  + (f"far_y={_far:.2f} >= {EXIT_STOP_FAR_Y_RATIO:.2f}" if _far is not None
                                     else f"{exit_last_far:.2f} 까지 내려온 뒤 화면 밑으로 지나감")
                                  + " -> 정지.", flush=True)
                            command = DriveCommand(steer=0, speed=0, reason="parking_logic_exit_stop_line")
                motor.send(command.steer, command.speed if motor_enabled else 0)
                if lidar_recorder is not None and lidar_recorder.dir is None and parallel_test:
                    # --parallel-test: nothing is kept until the exit starts
                    lidar.measure_queue.clear()
                    lidar.scan_queue.clear()
                    if drive_started and parking_logic_mission.state.name.startswith("EXIT"):
                        print("[parallel-test] 출차 시작 -> LiDAR 기록 시작 (q 로 종료하면 저장).", flush=True)
                        lidar_recorder.open()
                if lidar_recorder is not None and lidar_recorder.dir is not None:
                    lidar_recorder.log_frame(
                        frame_count, drive_started,
                        ((parallel_mission if parallel_active else parking_logic_mission).state.name
                         if drive_started else "WAITING"),
                        command.steer, command.speed if motor_enabled else 0, command.reason,
                    )
                    top = lidar_recorder.poll(lidar)
                    if display_enabled and top is not None:
                        cv2.imshow("lidar top-down", top)
                if ((parallel_test or parallel_active) and rear_res is not None
                        and lidar_recorder is not None and lidar_recorder.dir is not None):
                    rres = rear_res
                    rear_guide_n += 1
                    if rear_guide_file is None:
                        (lidar_recorder.dir / "rear").mkdir(exist_ok=True)
                        rear_guide_file = open(lidar_recorder.dir / "rear_guide.csv", "w", encoding="utf-8")
                        rear_guide_file.write("t_s,frame,phase,state,n_left,n_right,lateral,heading" + chr(10))
                    _ph = ((parallel_mission if parallel_active else parking_logic_mission).state.name
                           if drive_started else "WAITING")
                    _lat = "" if rres.lateral is None else f"{rres.lateral:.4f}"
                    _hd = "" if rres.heading is None else f"{rres.heading:.4f}"
                    rear_guide_file.write(f"{time.monotonic() - lidar_recorder.t0:.3f},{frame_count},{_ph},"
                                          f"{rres.state},{rres.n_left},{rres.n_right},{_lat},{_hd}" + chr(10))
                    if rres.debug is not None:
                        if rear_guide_n % 10 == 1:
                            cv2.imwrite(str(lidar_recorder.dir / "rear" / f"rear_{rear_guide_n:05d}.jpg"), rres.debug)
                            # raw frame too, so the guide can be re-run offline on clean pixels
                            cv2.imwrite(str(lidar_recorder.dir / "rear" / f"raw_{rear_guide_n:05d}.jpg"), rear_frame)
                            rear_guide_file.flush()
                        if display_enabled:
                            cv2.imshow("rear lane guide (parallel-test)", rres.debug)
                    if rear_guide_n % 30 == 1:
                        print(f"[parallel-test][rear] {_ph} lines={rres.state} L={rres.n_left} R={rres.n_right} "
                              f"lat={_lat or '--'} head={_hd or '--'}", flush=True)
                if (args.drive_only and not drive_only_end_logged
                        and command.reason.startswith("parking_logic_drive_only_end")):
                    drive_only_end_logged = True
                    print(f"[drive-only] {args.drive_only_s:.0f}s 주행 끝 -> 정지. "
                          "q 로 종료하면 LiDAR 기록이 저장됩니다.", flush=True)
                if drive_started and parallel_active:
                    parallel_phase_logger.update(parallel_mission.state, command, frame_count)
                    if not parallel_arc_logged and parallel_mission.state.name == "ARC_PAUSE":
                        parallel_arc_logged = True
                        _lat = parallel_mission.lateral_mm
                        _cx = parallel_mission.corner_x_at_trigger_m
                        print("[parking_parallel] 시작 위치: 앞 모서리 "
                              + ("--" if _cx is None else f"{_cx:+.2f} m")
                              + ", 왼쪽 차 옆면까지 "
                              + ("--" if _lat is None else f"{_lat / 1000:.2f} m")
                              + f" -> 좌 풀락 후진 {parallel_mission.arc_plan_m:.2f} m, "
                              f"직선 후진 {parallel_mission.straight_plan_m:.2f} m "
                              f"({parallel_mission.arc_plan_src})", flush=True)
                    if (parallel_mission.stopped_by_rear and not parallel_rear_logged):
                        parallel_rear_logged = True
                        print(f"[parking_parallel] 뒤쪽 {PARALLEL_REAR_STOP_MM:.0f} mm 안에 물체 -> 그 자리에서 정차.",
                              flush=True)
                    if parallel_mission.done:
                        print("[parking_parallel] "
                              + ("중단: 왼쪽에 차를 못 찾았습니다 -> 정지." if parallel_mission.aborted
                                 else "평행주차 + 출차 완료 -> 정지."), flush=True)
                        drive_started = False
                        motor.stop()
                elif drive_started:
                    phase_logger.update(parking_logic_mission.state, command, frame_count)
                    if parking_logic_mission.exit_done and EXIT_RESUME_AUTO:
                        if camera is not None and lane_detector is not None:
                            # Hand over to the normal lane-driving loop below.
                            print("[parking_logic] exit done -> resuming normal driving "
                                  "(auto lane following).", flush=True)
                            resume_auto = True
                            break
                        print("[parking_logic] exit done, but no front camera "
                              "(--no-guide) -> cannot resume auto; stopping.", flush=True)
                        drive_started = False
                        motor.stop()
                    elif parking_logic_mission.exit_done:
                        motor.stop()
                        if parallel_wanted:
                            # keep driving: the parallel mission starts from this stop pose
                            parallel_active = True
                            print("[parking_logic] exit done -> 평행주차 시작.", flush=True)
                        else:
                            print("[parking_logic] exit done -> 정지 (EXIT_RESUME_AUTO = False).", flush=True)
                            drive_started = False
                        if exit_camera_stop and camera is not None:
                            # The straight has stopped: the front camera is no longer needed.
                            camera.release()
                            camera = None
                            print("[parking_logic] 직진 정지 -> 전방 카메라 끔.", flush=True)
                            if display_enabled:
                                for _w in ("exit stop line (front)", "parking_logic guide"):
                                    try:
                                        cv2.destroyWindow(_w)
                                    except cv2.error:
                                        pass
                    if (not straight_plan_logged
                            and parking_logic_mission.state.name == "STOP_PAUSE"):
                        straight_plan_logged = True
                        lat = parking_logic_mission.lateral_mm
                        print(
                            "[parking_logic] lateral to parked cars="
                            + ("--" if lat is None else f"{lat / 1000:.2f} m")
                            + f" -> straight reverse {parking_logic_mission.straight_back_plan_s:.2f}s "
                            f"({parking_logic_mission.straight_back_plan_src})",
                            flush=True,
                        )
                if frame_count % PRINT_EVERY_N_FRAMES == 0:
                    print(
                        f"frame={frame_count} "
                        f"phase={parking_phase_label((parallel_mission if parallel_active else parking_logic_mission).state) if drive_started else 'waiting'} "
                        f"steer={command.steer:+d} "
                        f"speed={command.speed:+d} reason={command.reason} "
                        # 디버그: LiDAR 점 개수 + 첫 차량 감지 구간(오른쪽) 최소거리.
                        # right_mm 가 PARKING_SEARCH_DETECT_MM 이하로 내려가야 차량 감지 -> 정지 -> 후진.
                        # 평행주차 중에는 왼쪽 차의 (앞 모서리 x, 옆 거리)를 찍는다. x 가 시작 위치 값까지 올라오면 진입 시작.
                        f"lidar_pts={0 if last_lidar_scan is None else len(last_lidar_scan)} "
                        + ("left_car(front_x,lateral)=" + (lambda c: "--" if c is None else f"{c[0]:+.2f},{c[1]:.2f}")(
                            parallel_mission._left_car(last_lidar_scan))
                           if parallel_active else
                           f"right_mm={parking_logic_mission._sector_min_mm(last_lidar_scan, PARKING_LOGIC_SEARCH_SECTOR_ROS_DEG):.0f}"),
                        flush=True,
                    )

                key = read_console_key()
                if display_enabled:
                    k2 = cv2.waitKey(1) & 0xFF
                    if key == -1:
                        key = k2
                if key == ord("q"):
                    break
                if key == ord(" "):
                    drive_started = False
                    motor.stop()
                    print("Stopped. Press t/T to restart.")
                elif motor_enabled and not drive_started and is_start_key(key):
                    drive_started = True
                    print("Drive started.")
                if camera is None:
                    time.sleep(0.02)
            if not resume_auto:
                return
            # Exit finished: continue in the normal lane-driving loop below with the
            # same camera / lane model / motor / LiDAR, already started.
            args.mode = "auto"
            if display_enabled:
                for name in ("parking_logic guide", "parking_logic",
                             "parking_logic model input", "parking_logic lane result"):
                    try:
                        cv2.destroyWindow(name)
                    except cv2.error:
                        pass

        if args.mode == "manual":
            # Hold-to-drive (KartRider style): W/S=fwd/back, A/D=steer, only WHILE
            # held (release = stop). No YOLO/LiDAR -> light enough for 30 fps capture.
            manual_input = ManualInput()
            manual_input.start()
            cap_active = False
            cap_count = 0
            cap_last_s = 0.0
            cap_dir = None
            print("MANUAL hold-to-drive: hold W/S = fwd/back @150, A/D = steer @100. q = quit.")
            if args.capture_frame:
                print("  --capture-frame ON: press 'c' to start/stop 30 fps capture -> captures/.")
            try:
                while True:
                    ret, frame = camera.read()
                    if not ret or frame is None:
                        print("Camera frame read failed.")
                        break
                    frame_count += 1
                    if manual_input.quit_requested():
                        break

                    speed = (
                        MANUAL_DRIVE_POWER if manual_input.held("w")
                        else -MANUAL_DRIVE_POWER if manual_input.held("s")
                        else 0
                    )
                    steer = (
                        MANUAL_STEER_POWER if manual_input.held("d")
                        else -MANUAL_STEER_POWER if manual_input.held("a")
                        else 0
                    )
                    motor.send(steer, speed if motor_enabled else 0)

                    if args.capture_frame and manual_input.take_capture_toggle():
                        cap_active = not cap_active
                        if cap_active and cap_dir is None:
                            cap_dir = CAPTURE_DIR / time.strftime("manual_%Y%m%d_%H%M%S")
                            cap_dir.mkdir(parents=True, exist_ok=True)
                        print(
                            f"Capture {'STARTED -> ' + str(cap_dir) if cap_active else 'stopped'}",
                            flush=True,
                        )
                    if cap_active and cap_dir is not None:
                        now = time.time()
                        if now - cap_last_s >= 1.0 / CAPTURE_FPS:
                            cap_last_s = now
                            cv2.imwrite(str(cap_dir / f"frame_{cap_count:06d}.jpg"), frame)
                            cap_count += 1

                    if display_enabled:
                        disp = frame.copy()
                        cv2.putText(
                            disp,
                            f"MANUAL steer={steer:+d} speed={speed:+d} cap={'ON' if cap_active else 'off'}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA,
                        )
                        cv2.imshow("CTRL_ZERO", disp)
                        if (cv2.waitKey(1) & 0xFF) == ord("q"):
                            break
            finally:
                manual_input.stop()
            return

        while True:
            ret, frame = camera.read()
            if not ret or frame is None:
                print("Camera frame read failed.")
                break

            frame_count += 1
            lane = lane_detector.detect(frame)

            if lidar is not None and frame_count % max(LIDAR_POLL_EVERY_N_FRAMES, 1) == 0:
                try:
                    last_lidar_scan = lidar.read_scan()
                    last_obstacle = analyze_obstacles(last_lidar_scan, lidar_config)
                except Exception as exc:  # pragma: no cover - hardware dependent
                    print(f"LiDAR read failed: {exc}")
                    last_lidar_scan = None
                    last_obstacle = ObstacleDecision.clear()

            if args.mode == "manual" and time.time() > manual_steer_until:
                manual_steer = 0

            lane_for_control = lane
            traffic_obj = traffic_light_object(lane_for_control.objects)
            frame_area = float(max(lane_for_control.annotated.shape[0] * lane_for_control.annotated.shape[1], 1))
            raw_traffic_state = lane_for_control.traffic_light_state
            if TRAFFIC_LINE:
                # Crosswalk-pattern mode (traffic light colour ignored for the
                # stop): stop when the crosswalk pattern's leading edge is within
                # TRAFFIC_LINE_STOP_GAP_RATIO of the car.  The stop latches and a
                # green light releases it (then GREEN_COOLDOWN ignores the pattern).
                stop_line = detect_stop_line(frame, lane.lane_references, STOP_LINE_CONFIG)
                if display_enabled:
                    draw_stop_line(lane_for_control.annotated, stop_line, TRAFFIC_LINE_STOP_GAP_RATIO)
                if (raw_traffic_state or "").lower().strip() != "green":
                    # Stop only when a traffic light is detected TOGETHER with
                    # the crosswalk pattern within the stop gap.
                    raw_traffic_state = (
                        "red"
                        if traffic_obj is not None and stop_line_reached(stop_line, TRAFFIC_LINE_STOP_GAP_RATIO)
                        else "unknown"
                    )
            elif (raw_traffic_state or "").lower().strip() == "red" and not traffic_light_meets_stop_width(
                traffic_obj, lane_for_control.annotated.shape[1], TRAFFIC_LIGHT_STOP_WIDTH_RATIO
            ):
                # Red seen but the light is still too narrow (partly in view):
                # don't latch the stop yet.
                raw_traffic_state = "unknown"
            safety = build_safety_decision(
                lidar=last_obstacle,
                traffic_light_state=traffic_latch.update(raw_traffic_state),
                traffic_light_object=traffic_obj,
                traffic_light_frame_area=frame_area,
                traffic_light_min_stop_area_ratio=TRAFFIC_LIGHT_STOP_AREA_RATIO,
            )
            if drive_started:
                if args.mode == "parking_sim":
                    # Parking runs standalone off LiDAR; the lane controller and
                    # obstacle mission are bypassed entirely.
                    parking_command = parking_sim_mission.step(last_lidar_scan)
                    command = parking_command or DriveCommand(steer=0, speed=0, reason="parking_sim_idle")
                else:
                    if args.mode == "auto":
                        # obstacle_automatic: follow the lane we avoided into.
                        lane_for_control = lock_lane_detection(lane_for_control, obstacle_mission.locked_lane_label())
                    base_command = controller.compute(
                        lane_for_control,
                        safety,
                        args.mode,
                        manual_steer=manual_steer,
                        manual_speed=manual_speed,
                    )
                    mission_command = None
                    if args.mode == "auto":
                        mission_command = obstacle_mission.step(
                            objects=lane.objects,
                            current_lane=lane.lane_label or lane.lane_pair_label,
                            frame_width=lane.annotated.shape[1],
                            frame_height=lane.annotated.shape[0],
                            lidar_scan=last_lidar_scan,
                            heading_deg=lane.heading_deg,
                            offset_norm=lane.offset_norm,
                            lane_follow_steer=base_command.steer,
                            cruise_speed=controller.config.max_speed,
                            hold=safety.reason == "traffic_light_stop",
                            lane_references=lane.lane_references,
                        )
                        locked_label = obstacle_mission.locked_lane_label()
                        if mission_command is None and locked_label and lane_for_control.lane_label != locked_label:
                            # Avoidance released this frame: recompute (stateless
                            # contest controller) on the locked target lane.
                            lane_for_control = lock_lane_detection(lane_for_control, locked_label)
                            base_command = controller.compute(
                                lane_for_control,
                                safety,
                                args.mode,
                                manual_steer=manual_steer,
                                manual_speed=manual_speed,
                            )
                    command = apply_obstacle_mission_override(base_command, mission_command, safety)
            elif free_input is not None:
                command = _free_manual_command(free_input)
            else:
                command = DriveCommand(steer=0, speed=0, reason="waiting_for_start")
            motor.send(command.steer, command.speed if motor_enabled else 0)

            # Obstacle-detection telemetry for the UI alert, the console, and the
            # log.  Only meaningful in auto mode where the mission runs.
            obstacle_detected = args.mode == "auto" and obstacle_mission.obstacle_alert
            obstacle_status = None
            if args.mode == "auto":
                obstacle_status = obstacle_mission.debug_status()
                obstacle_status["detected"] = obstacle_detected
                obstacle_status["raw_lane_label"] = lane.lane_label or lane.lane_pair_label
                debug_line = _format_obstacle_debug(obstacle_status)
                if obstacle_detected and not prev_obstacle_detected:
                    print(f"[OBSTACLE] DETECTED frame={frame_count} {debug_line}", flush=True)
                elif not obstacle_detected and prev_obstacle_detected:
                    print(f"[OBSTACLE] CLEARED  frame={frame_count} {debug_line}", flush=True)
                if OBSTACLE_LOG_EVERY_FRAME:
                    print(f"[OBS] f={frame_count} {debug_line}", flush=True)
            prev_obstacle_detected = obstacle_detected

            now = time.perf_counter()
            elapsed = now - last_time
            last_time = now
            fps = 0.9 * fps + 0.1 * (1.0 / elapsed) if elapsed > 0 else fps

            if frame_count % PRINT_EVERY_N_FRAMES == 0:
                print(
                    f"frame={frame_count} fps={fps:.1f} conf={lane_for_control.confidence:.2f} "
                    f"steer={command.steer:+d} speed={command.speed:+d} reason={command.reason} "
                    f"obstacle={'!' if obstacle_detected else '-'}",
                    flush=True,
                )

            logger.log(frame, args.mode, args.backend, lane_for_control, safety, command, obstacle_status)

            key = -1
            if display_enabled:
                display = lane_for_control.annotated
                draw_status(display, lane_for_control, safety, command, args.mode, args.backend, fps, motor_enabled, obstacle_detected)
                cv2.imshow("CTRL_ZERO", display)
                if SHOW_MASK_WINDOW and lane_for_control.mask is not None:
                    cv2.imshow("CTRL_ZERO lane mask", lane_for_control.mask)
                key = cv2.waitKey(1) & 0xFF
            else:
                key = read_console_key()

            if key == ord("q"):
                break
            started_this_frame = False
            if key == ord(" "):
                # Space: stop immediately and hand control to manual WASD driving.
                # Drive stays armed so w/s/a/d work at once (speed starts at 0).
                args.mode = "manual"
                manual_speed = 0
                manual_steer = 0
                manual_steer_until = 0.0
                motor.stop()
                print("Stopped. MANUAL mode: w/s speed, a/d steer, c center.")
            elif motor_enabled and not drive_started and is_start_key(key):
                drive_started = True
                started_this_frame = True
                print("Drive started.")
            elif key in (ord("+"), ord("=")):
                controller.config.max_speed = int(clamp(controller.config.max_speed + 5, 0, MAX_SPEED))
            elif key in (ord("-"), ord("_")):
                controller.config.max_speed = int(clamp(controller.config.max_speed - 5, MIN_SPEED, MAX_SPEED))
            elif key == ord("l"):
                logger.set_enabled(not logger.config.enabled)
                print(f"Logging {'enabled' if logger.config.enabled else 'disabled'}")

            if args.mode == "manual" and not started_this_frame:
                if key == ord("w"):
                    manual_speed = int(clamp(manual_speed + MANUAL_SPEED_STEP, -MAX_SPEED, MAX_SPEED))
                elif key == ord("s"):
                    manual_speed = int(clamp(manual_speed - MANUAL_SPEED_STEP, -MAX_SPEED, MAX_SPEED))
                elif key == ord("a"):
                    manual_steer = -int(clamp(MANUAL_STEER_POWER, 0, MAX_STEER))
                    manual_steer_until = time.time() + MANUAL_STEER_HOLD_MS / 1000.0
                elif key == ord("d"):
                    manual_steer = int(clamp(MANUAL_STEER_POWER, 0, MAX_STEER))
                    manual_steer_until = time.time() + MANUAL_STEER_HOLD_MS / 1000.0
                elif key == ord("c"):
                    manual_steer = 0
                    manual_steer_until = 0.0
    finally:
        if free_input is not None:
            free_input.stop()
        motor.close()
        if camera is not None:
            camera.release()
        if rear_camera is not None:
            rear_camera.release()
        if lidar is not None:
            lidar.close()
        if lidar_recorder is not None:
            # after lidar.close(): drains what the reader thread queued last,
            # then writes scans.npz, overview.png and summary.txt
            lidar_recorder.close(lidar)
        logger.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
