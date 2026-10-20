# ============================================================
# MediaPipe Hand Landmarker 包裝（Tasks API，VIDEO 模式：會利用前一幀做追蹤，比逐張偵測穩又快）
#
# 第一次執行會自動下載模型 hand_landmarker.task（約 7.5 MB）到 models/，
# 沒有網路時請手動下載 MODEL_URL 放到同一個位置。
#
# 輸入的畫面必須是「已經左右鏡像」的：mediapipe 的左右手標籤是假設自拍鏡像畫面，
# 鏡像後 "Right" 就是使用者真正的右手。
# ============================================================

import os
import time
import urllib.request

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from gesture_logic import Hand

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "hand_landmarker.task")

# 畫骨架用的連線
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def ensure_model(path=MODEL_PATH):
    if os.path.isfile(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"[手部追蹤] 下載模型 {MODEL_URL}")
    tmp = path + ".part"
    urllib.request.urlretrieve(MODEL_URL, tmp)
    os.replace(tmp, path)
    return path


class HandTracker:
    def __init__(self, num_hands=2, det_conf=0.6, presence_conf=0.5, track_conf=0.5,
                 model_path=MODEL_PATH):
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=ensure_model(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=det_conf,
            min_hand_presence_confidence=presence_conf,
            min_tracking_confidence=track_conf,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        self._last_ts = -1

    def process(self, frame_bgr):
        """frame_bgr：已鏡像的 BGR 畫面。回傳 list[Hand]（像素座標）"""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.monotonic() - self._t0) * 1000)
        if ts <= self._last_ts:          # VIDEO 模式的時間戳必須嚴格遞增
            ts = self._last_ts + 1
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)

        hands = []
        for i, lms in enumerate(result.hand_landmarks):
            pts = np.array([[p.x * w, p.y * h] for p in lms], dtype=float)
            label, score = "", 1.0
            if i < len(result.handedness) and result.handedness[i]:
                cat = result.handedness[i][0]
                label, score = cat.category_name, float(cat.score)
            hands.append(Hand(landmarks=pts, label=label, score=score))
        return hands

    def close(self):
        self._landmarker.close()
