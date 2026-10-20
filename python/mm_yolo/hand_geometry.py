# ============================================================
# 手部幾何（只依賴 numpy，MediaPipe / YOLO26 兩種後端共用，可離線測試）
#
#   1. 深度：手掌在畫面上的大小 -> 手到鏡頭的距離（針孔相機 Z = f * 手掌實際長度 / 手掌像素長度）
#      再用 Z 把手掌中心的像素座標換算成相機座標 (X 右, Y 下, Z 遠離鏡頭)，單位公尺。
#      三個軸都用同一個 Z 換算，所以就算手掌實際長度設得不準，三軸的比例還是一致
#      （只差一個整體倍率，用離合 + 增益操作時感覺不出來）。
#   2. 手指彎曲：每根手指兩個特徵 (根部, 末段)，對應夾爪每一爪的 _2 / _3 關節
#      - 有 z（MediaPipe）：用 3D 骨節夾角，手指朝鏡頭彎也量得準
#      - 沒有 z（YOLO26 只有 2D）：改用「長度比」（彎起來投影會變短），手指朝鏡頭彎時夾角會失真，
#        長度比比較不受影響
#   （A/B 爪固定在三指 120° 對稱，不量食指中指的張開角度）
#
# 關鍵點編號跟 MediaPipe Hands 相同（Ultralytics hand-keypoints 資料集也是同一個順序）：
#   0 手腕 | 1-4 大拇指 CMC/MCP/IP/TIP | 5-8 食指 | 9-12 中指 | 13-16 無名指 | 17-20 小指
# 座標：已鏡像畫面的像素 (x 右, y 下)；z 跟 MediaPipe 一樣是「相對手腕、越小越靠近鏡頭」，
#       已經乘上畫面寬度換成跟 x 同單位的像素（沒有 z 的後端填 0，has_z = False）。
# ============================================================

import math
from dataclasses import dataclass

import numpy as np

WRIST = 0
THUMB = (1, 2, 3, 4)
INDEX = (5, 6, 7, 8)
MIDDLE = (9, 10, 11, 12)
RING = (13, 14, 15, 16)
PINKY = (17, 18, 19, 20)
PALM_IDX = (0, 5, 9, 13, 17)
# 夾爪三爪 <- 手指：C = 大拇指（單獨一指，跟人手一樣跟另外兩指對握）、A = 食指、B = 中指
FINGER_OF_JAW = {"A": INDEX, "B": MIDDLE, "C": THUMB}
JAWS = ("A", "B", "C")

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


@dataclass
class Hand:
    """一隻手的偵測結果"""
    landmarks: np.ndarray            # (21, 3) 像素座標；z 見檔頭說明
    has_z: bool = False
    label: str = ""                  # "Left" / "Right"（MediaPipe 才有；YOLO 是空字串）
    score: float = 1.0
    kp_conf: np.ndarray = None       # (21,) 每個關鍵點的信心值（YOLO 才有）
    hold_grip: bool = False          # 結合：這一幀手指資訊不可靠（只有 YOLO、又沒有可借用的 z），夾爪維持上一幀
    source: str = ""                 # 結合：這隻手的來源 "both" / "mediapipe" / "yolo"
    finger_lm: np.ndarray = None     # 結合：算手指彎曲用的關鍵點（MediaPipe 原始 3D）；None = 用 landmarks


# ------------------------------------------------------------
# 基本量
# ------------------------------------------------------------
def palm_center(lm):
    return np.asarray(lm, dtype=float)[list(PALM_IDX), :2].mean(axis=0)


def _len(a, b):
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def palm_axes(lm, use_z=True):
    """(長 L, 寬 B)：手腕 -> 中指根部、食指根部 -> 小指根部（像素）"""
    lm = np.asarray(lm, dtype=float)
    p = lm if use_z else lm[:, :2]
    return _len(p[WRIST], p[9]), _len(p[5], p[17])


def palm_size_px(lm, use_z=True, breadth_ratio=0.70):
    """手掌大小（以「手腕到中指根部」為單位的像素長度），對手掌轉動不敏感：
    手掌繞水平軸轉（手指倒向 / 遠離鏡頭）時長度 L 會被壓縮、寬度 B 不變；
    繞垂直軸轉（側過去）時 B 被壓縮、L 不變。取兩者換算後較大的那一個，
    任何一個方向轉都還有另一軸撐著。breadth_ratio = 寬 / 長（個人差異，校正時會量）。"""
    L, B = palm_axes(lm, use_z)
    return max(L, B / max(breadth_ratio, 1e-3)) + 1e-6


def hand_scale_2d(lm):
    """2D 手腕到中指根部的距離（像素），手形判斷用"""
    lm = np.asarray(lm, dtype=float)
    return _len(lm[WRIST, :2], lm[9, :2]) + 1e-6


def focal_px(width, hfov_deg):
    """水平視角 -> 焦距（像素）"""
    return (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def hand_position_cam(palm_px, palm_size, width, height, hfov_deg, palm_m):
    """手掌中心 -> 相機座標 (X 右, Y 下, Z 遠離鏡頭)，公尺"""
    f = focal_px(width, hfov_deg)
    z = f * palm_m / max(palm_size, 1e-6)
    x = (palm_px[0] - width / 2.0) * z / f
    y = (palm_px[1] - height / 2.0) * z / f
    return np.array([x, y, z])


# ------------------------------------------------------------
# 手指彎曲特徵
# ------------------------------------------------------------
def _angle_deg(v1, v2):
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    c = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(c))


def finger_features_3d(lm, chain):
    """四指：(根部 MCP 彎曲角, 中段 PIP + 末段 DIP 彎曲角)，度。
    大拇指：(對掌程度 = 指尖離中指根部的距離 / 手掌長, IP + MCP 彎曲角)"""
    lm = np.asarray(lm, dtype=float)
    a, b, c, d = chain
    if chain == THUMB:
        L = _len(lm[WRIST], lm[9]) + 1e-6
        opp = _len(lm[d], lm[9]) / L
        bend = _angle_deg(lm[b] - lm[a], lm[c] - lm[b]) + _angle_deg(lm[c] - lm[b], lm[d] - lm[c])
        return opp, bend
    mcp = _angle_deg(lm[a] - lm[WRIST], lm[b] - lm[a])
    pip = _angle_deg(lm[b] - lm[a], lm[c] - lm[b])
    dip = _angle_deg(lm[c] - lm[b], lm[d] - lm[c])
    return mcp, pip + dip


def finger_features_2d(lm, chain, palm_len):
    """沒有 z 時的特徵（長度比，彎起來投影變短 -> 數值變小）：
    四指：(手腕到 PIP 的距離, PIP 到指尖的距離)；大拇指：(指尖到中指根部, 指尖到拇指 MCP)；都除以手掌長"""
    p = np.asarray(lm, dtype=float)[:, :2]
    a, b, c, d = chain
    L = max(palm_len, 1e-6)
    if chain == THUMB:
        return _len(p[d], p[9]) / L, _len(p[d], p[b]) / L
    return _len(p[b], p[WRIST]) / L, _len(p[d], p[b]) / L


def finger_features(hand, palm_len_px=None):
    """回傳 {jaw: (f_root, f_distal)}；hand.has_z 決定用 3D 夾角還是 2D 長度比（結合時用 finger_lm）"""
    lm = hand.landmarks if hand.finger_lm is None else hand.finger_lm
    if hand.has_z:
        return {j: finger_features_3d(lm, FINGER_OF_JAW[j]) for j in JAWS}
    L = palm_len_px if palm_len_px is not None else palm_size_px(lm, use_z=False)
    return {j: finger_features_2d(lm, FINGER_OF_JAW[j], L) for j in JAWS}


# 每個特徵「張開 -> 握緊」的預設範圍（沒有校正檔時用；按 K 校正會換成自己手的數值）
#   3d：四指 (MCP 角, PIP+DIP 角)；拇指 (對掌距離比, IP+MCP 角)
#   2d：四指 (手腕-PIP 長度比, PIP-指尖 長度比)；拇指 (指尖-中指根部, 指尖-拇指MCP)
DEFAULT_RANGES = {
    "3d": {
        "A": ((15.0, 80.0), (20.0, 160.0)),
        "B": ((15.0, 80.0), (20.0, 160.0)),
        "C": ((0.95, 0.45), (15.0, 90.0)),
    },
    "2d": {
        "A": ((1.42, 1.08), (0.45, 0.20)),
        "B": ((1.48, 1.10), (0.50, 0.22)),
        "C": ((0.95, 0.45), (0.55, 0.30)),
    },
}


def normalize(v, rng):
    """把特徵依 (張開值, 握緊值) 線性換成 0~1（範圍方向可以是遞增或遞減）"""
    lo, hi = rng
    if abs(hi - lo) < 1e-9:
        return 0.0
    return float(np.clip((v - lo) / (hi - lo), 0.0, 1.0))


# ------------------------------------------------------------
# YOLO26 + MediaPipe 結合（分工）
#   兩個模型犯的錯不太一樣，平均起來誤差比較小（資料集上 5.3~5.7% -> 4.6% 手掌長），也比較少追丟。
#   - 手的位置 / 大小（手臂）：兩個都找到就左右上下取平均（YOLO 信心太低的點只用 MediaPipe），z 用 MediaPipe 的
#   - 手指彎曲（夾爪）：只用 MediaPipe 原始的 3D 關鍵點（finger_lm）。平均後的左右上下配 MediaPipe 的 z，
#     3D 手形不一致，算出來的手指角度會亂跳（錄影測試：拇指讀數在 55% 和 100% 之間跳）
#   - 只有 MediaPipe：照用
#   - 只有 YOLO：手臂照常跟（借最近一次 MediaPipe 的 z 算手掌大小），夾爪維持上一幀（hold_grip）
# ------------------------------------------------------------
class ZMemory:
    """記住每隻手最近一次 MediaPipe 的 z（相對手腕、以手掌長為單位），給只有 YOLO 的幀借用"""

    def __init__(self, max_age=0.5):
        self.max_age = max_age
        self.items = []                              # [(t, 手掌中心, 手掌長 2D, z / 手掌長)]

    def remember(self, lm, t):
        L = hand_scale_2d(lm)
        z = (lm[:, 2] - lm[WRIST, 2]) / L
        self.items = [it for it in self.items if np.linalg.norm(it[1] - palm_center(lm)) > L] + \
                     [(t, palm_center(lm), L, z)]

    def borrow(self, lm2d, t):
        self.items = [it for it in self.items if t - it[0] <= self.max_age]
        c, L = palm_center(lm2d), hand_scale_2d(lm2d)
        best = min(self.items, key=lambda it: np.linalg.norm(it[1] - c), default=None)
        if best is None or np.linalg.norm(best[1] - c) > 1.5 * L:
            return None
        return best[3] * L


def fuse_hands(mp_hands, yolo_hands, t, zmem, conf_min=0.35, match_frac=0.6):
    """MediaPipe（有 z）+ YOLO（2D + 信心值）-> 結合後的 list[Hand]"""
    out, used = [], set()
    for m in mp_hands:
        L = hand_scale_2d(m.landmarks)
        c = palm_center(m.landmarks)
        best, best_d = None, match_frac * L
        for i, y in enumerate(yolo_hands):
            d = np.linalg.norm(palm_center(y.landmarks) - c)
            if i not in used and d < best_d:
                best, best_d = i, d
        lm = np.asarray(m.landmarks, dtype=float).copy()
        src = "mediapipe"
        if best is not None:
            used.add(best)
            y = yolo_hands[best]
            w = np.ones(21) if y.kp_conf is None else (np.asarray(y.kp_conf) >= conf_min).astype(float)
            lm[:, :2] = (lm[:, :2] + w[:, None] * y.landmarks[:, :2]) / (1.0 + w[:, None])
            src = "both"
        zmem.remember(lm, t)
        out.append(Hand(landmarks=lm, has_z=True, label=m.label, score=max(m.score, 0.0), source=src,
                        finger_lm=np.asarray(m.landmarks, dtype=float)))
    for i, y in enumerate(yolo_hands):
        if i in used:
            continue
        lm = np.asarray(y.landmarks, dtype=float).copy()
        z = zmem.borrow(lm, t)
        if z is not None:
            lm[:, 2] = z
        out.append(Hand(landmarks=lm, has_z=z is not None, score=y.score, hold_grip=True, source="yolo"))
    return out


# ------------------------------------------------------------
# 假手（單元測試 / 滑鼠模式用）：3D 骨架，手掌朝鏡頭、手指朝上
# ------------------------------------------------------------
_FINGER_BASE = {   # 根部位置 (x, y)（手掌長 = 1）、指骨長度、伸直時的方向角（度，0 = 朝上，正 = 往小指側）
    INDEX: ((-0.30, 0.95), (0.42, 0.25, 0.20), 0.0),
    MIDDLE: ((-0.08, 1.00), (0.46, 0.29, 0.21), 0.0),
    RING: ((0.13, 0.95), (0.43, 0.27, 0.20), 8.0),
    PINKY: ((0.32, 0.85), (0.33, 0.20, 0.18), 16.0),
}


def _rot_toward_cam(direction, angle_deg):
    """把方向向量往鏡頭方向 (-z) 彎 angle_deg（手指彎曲）"""
    d = direction / np.linalg.norm(direction)
    a = math.radians(angle_deg)
    return d * math.cos(a) + np.array([0.0, 0.0, -1.0]) * math.sin(a)


def synthetic_hand(center, scale=60.0, curl=None, spread_deg=8.0, thumb=(0.0, 0.0),
                   others_curl=None, label="", has_z=True):
    """center：手掌中心像素；scale：手掌長（手腕到中指根部）的像素長度
    curl：{"A": (mcp 角, pip+dip 角), "B": (...)}（度）；thumb：(對掌 0~1, 彎曲 0~1)
    spread_deg：食指相對中指往外張的角度；others_curl：無名指 / 小指的 (mcp, pip+dip)，預設跟中指一樣
    回傳 Hand（像素座標，y 向下，z 越小越靠近鏡頭）"""
    curl = curl or {}
    pts = np.zeros((21, 3))
    a_curl = curl.get("A", (0.0, 0.0))
    b_curl = curl.get("B", (0.0, 0.0))
    oc = others_curl if others_curl is not None else b_curl
    per_finger = {INDEX: (a_curl, -spread_deg), MIDDLE: (b_curl, 0.0), RING: (oc, 0.0), PINKY: (oc, 0.0)}
    for chain, ((bx, by), bones, ang0) in _FINGER_BASE.items():
        (mcp, pipdip), extra = per_finger[chain]
        ang = math.radians(ang0 + extra)
        d0 = np.array([math.sin(ang), 1.0 * math.cos(ang), 0.0])
        p = np.array([bx, by, 0.0])
        pts[chain[0]] = p
        bends = (mcp, pipdip * 0.55, pipdip * 0.45)
        total = 0.0
        for k in range(3):
            total += bends[k]
            p = p + _rot_toward_cam(d0, total) * bones[k]
            pts[chain[k + 1]] = p
    # 大拇指：對掌 = 從往外張 (-50°) 往手掌收 (-10°)；彎曲 = MCP / IP 往手掌中心折
    opp, bend = thumb
    ang = math.radians(-50.0 + 40.0 * opp)
    d = np.array([math.sin(ang), math.cos(ang), 0.0])
    p = np.array([-0.22, 0.22, 0.0])
    pts[1] = p
    total = 0.0
    for k, (ln, b) in enumerate(zip((0.38, 0.32, 0.27), (0.0, 40.0 * bend, 50.0 * bend))):
        total += b
        dk = d * math.cos(math.radians(total)) + np.array([1.0, 0.0, 0.0]) * math.sin(math.radians(total))
        p = p + dk * ln
        pts[2 + k] = p
    # 手掌座標 -> 像素：y 往上 -> 畫面 y 往下；z 同 x 的比例
    lm = np.zeros((21, 3))
    lm[:, 0] = pts[:, 0] * scale
    lm[:, 1] = -pts[:, 1] * scale
    lm[:, 2] = pts[:, 2] * scale
    lm[:, :2] += np.asarray(center, dtype=float) - lm[list(PALM_IDX), :2].mean(axis=0)
    if not has_z:
        lm[:, 2] = 0.0
    return Hand(landmarks=lm, has_z=has_z, label=label)
