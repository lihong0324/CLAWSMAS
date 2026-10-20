# ============================================================
# 手部 21 點追蹤：兩種後端，輸出同一種 Hand（hand_geometry.Hand）
#
#   mediapipe  MediaPipe Hand Landmarker（CPU，VIDEO 模式會利用前一幀追蹤）
#              有相對深度 z -> 手指彎曲用 3D 夾角，手指朝鏡頭彎也量得準；有左右手標籤
#              第一次執行自動下載模型 hand_landmarker.task 到 models/
#   yolo       Ultralytics YOLO26-pose（GPU），用 train_yolo_hand.py 在 hand-keypoints 資料集
#              訓練出來的 21 點手部模型（官方沒有提供訓練好的手部權重）
#              只有 2D (x, y) + 每點信心值；沒有左右手標籤（靠畫面位置 / 追蹤分配）
#   fusion     兩個一起跑（YOLO 在背景執行緒用 GPU、MediaPipe 同時用 CPU），再用 hand_geometry.fuse_hands 結合：
#              左右上下取平均、z 用 MediaPipe 的；只有 YOLO 找到時借最近一次的 z
#
# 輸入的畫面必須是「已經左右鏡像」的（像照鏡子）：MediaPipe 的左右手標籤是假設自拍鏡像畫面。
# ============================================================

import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from hand_geometry import HAND_CONNECTIONS, Hand, ZMemory, fuse_hands  # noqa: F401  (HAND_CONNECTIONS 給 HUD 用)

HERE = os.path.dirname(os.path.abspath(__file__))
MP_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                "hand_landmarker/float16/latest/hand_landmarker.task")
MP_MODEL_PATH = os.path.join(HERE, "models", "hand_landmarker.task")
YOLO_DEFAULT_WEIGHTS = os.path.join(HERE, "models", "yolo26n-hand.pt")


def _ensure_mp_model(path=MP_MODEL_PATH):
    if os.path.isfile(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"[手部追蹤] 下載模型 {MP_MODEL_URL}")
    tmp = path + ".part"
    urllib.request.urlretrieve(MP_MODEL_URL, tmp)
    os.replace(tmp, path)
    return path


class MediaPipeTracker:
    name = "MediaPipe"
    has_z = True

    def __init__(self, num_hands=2, det_conf=0.6, presence_conf=0.5, track_conf=0.5):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        self._mp = mp
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=_ensure_mp_model()),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=det_conf,
            min_hand_presence_confidence=presence_conf,
            min_tracking_confidence=track_conf,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        self._last_ts = -1

    def process(self, frame_bgr, t=None):
        """t：這一幀的時間（秒）；None = 用現在時間。離線重播錄影時傳影片的時間戳記，追蹤行為才跟現場一樣"""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = int(((time.monotonic() - self._t0) if t is None else t) * 1000)
        if ts <= self._last_ts:                       # VIDEO 模式的時間戳必須嚴格遞增
            ts = self._last_ts + 1
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)
        hands = []
        for i, lms in enumerate(result.hand_landmarks):
            # z：MediaPipe 是以手腕為原點、跟 x 同一個尺度（除以畫面寬），乘回 w 變成像素
            pts = np.array([[p.x * w, p.y * h, p.z * w] for p in lms], dtype=float)
            label, score = "", 1.0
            if i < len(result.handedness) and result.handedness[i]:
                cat = result.handedness[i][0]
                label, score = cat.category_name, float(cat.score)
            hands.append(Hand(landmarks=pts, has_z=True, label=label, score=score))
        return hands

    def close(self):
        self._landmarker.close()


class YoloHandTracker:
    name = "YOLO26"
    has_z = False

    def __init__(self, weights=YOLO_DEFAULT_WEIGHTS, conf=0.45, imgsz=640, device=None, half=True, max_hands=2):
        if not os.path.isfile(weights):
            raise FileNotFoundError(
                f"找不到 YOLO 手部權重 {weights}\n"
                "Ultralytics 沒有提供訓練好的 21 點手部模型，先跑一次訓練：\n"
                "  python train_yolo_hand.py            # 在 hand-keypoints 資料集上微調 yolo26n-pose\n"
                "或用 --yolo-weights 指定別的 .pt / .engine / .onnx")
        from ultralytics import YOLO
        import torch
        self.model = YOLO(weights, task="pose")
        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
        self.half = bool(half and self.device != "cpu")
        self.conf, self.imgsz, self.max_hands = conf, imgsz, max_hands
        kpt = None
        try:
            kpt = self.model.model.yaml.get("kpt_shape")
        except AttributeError:
            pass
        if kpt is not None and int(kpt[0]) != 21:
            raise RuntimeError(f"{weights} 的關鍵點數量是 {kpt[0]}，不是手部的 21 點"
                               "（yolo26n-pose.pt 是人體 17 點模型，要先用 train_yolo_hand.py 訓練）")
        print(f"[YOLO] 載入 {weights}（device={self.device}, half={self.half}）")

    def process(self, frame_bgr, t=None):
        res = self.model.predict(frame_bgr, conf=self.conf, imgsz=self.imgsz, max_det=self.max_hands, device=self.device,
                                 quantize=16 if self.half else 32, verbose=False)[0]   # 新版用 quantize 取代 half
        kps = res.keypoints
        if kps is None or len(kps) == 0:
            return []
        xy = kps.xy.cpu().numpy()
        if xy.shape[1] != 21:
            raise RuntimeError(f"模型輸出 {xy.shape[1]} 個關鍵點，不是手部的 21 點")
        kconf = kps.conf.cpu().numpy() if kps.conf is not None else None
        bconf = res.boxes.conf.cpu().numpy() if res.boxes is not None else np.ones(len(xy))
        hands = []
        for i in range(len(xy)):
            lm = np.zeros((21, 3))
            lm[:, :2] = xy[i]
            hands.append(Hand(landmarks=lm, has_z=False, label="", score=float(bconf[i]),
                              kp_conf=None if kconf is None else kconf[i].astype(float)))
        return hands

    def close(self):
        pass


class FusionTracker:
    name = "結合"
    has_z = True

    def __init__(self, yolo_weights=YOLO_DEFAULT_WEIGHTS, yolo_conf=0.45, yolo_imgsz=640, max_hands=2):
        self.yolo = YoloHandTracker(yolo_weights, conf=yolo_conf, imgsz=yolo_imgsz, max_hands=max_hands)
        self.mp = MediaPipeTracker(num_hands=max_hands)
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._zmem = ZMemory()
        self._t0 = time.monotonic()
        self.last_sources = []

    def process(self, frame_bgr, t=None):
        fut = self._pool.submit(self.yolo.process, frame_bgr)      # GPU，跟下面的 MediaPipe（CPU）平行
        t = time.monotonic() - self._t0 if t is None else t
        mp_hands = self.mp.process(frame_bgr, t)
        yolo_hands = fut.result()
        hands = fuse_hands(mp_hands, yolo_hands, t, self._zmem)
        self.last_sources = [h.source for h in hands]
        return hands

    def close(self):
        self._pool.shutdown(wait=False)
        self.mp.close()


def create_tracker(backend, yolo_weights=None, yolo_conf=0.45, yolo_imgsz=640, max_hands=2):
    """max_hands：最多找幾隻手。只找 2 隻的話，畫面裡有第三隻手時模型會自己挑兩隻，正在操作的手可能被擠掉；
    多找幾隻再由 gesture_logic.assign_hands 挑出正在追蹤的那兩隻"""
    if backend == "mediapipe":
        return MediaPipeTracker(num_hands=max_hands)
    if backend == "yolo":
        return YoloHandTracker(yolo_weights or YOLO_DEFAULT_WEIGHTS, conf=yolo_conf, imgsz=yolo_imgsz,
                               max_hands=max_hands)
    if backend == "fusion":
        return FusionTracker(yolo_weights or YOLO_DEFAULT_WEIGHTS, yolo_conf, yolo_imgsz, max_hands=max_hands)
    raise ValueError(f"未知的後端 {backend}（mediapipe / yolo / fusion）")
