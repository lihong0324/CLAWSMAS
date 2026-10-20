# ============================================================
# 手勢 -> 控制數值的純邏輯（只依賴 numpy，不碰相機 / mediapipe / OpenCV，可離線測試）
#
# 右手 = 手臂（畫面右側的圓）：用「手形」切換軸，不用換位置
#   ✊ 握拳       水平移動：手往上 / 下 / 左 / 右 = 手臂往 前 / 後 / 左 / 右
#   ☝ 只伸食指   升降：手往上 = 上升、往下 = 下降（左右不作用）
#   🖐 張開手     放開（輸出歸零），可以張開手把手移回中間再握
#   「前」= 遠離畫面鏡頭、「右」= 畫面右邊（Isaac 端依目前視角換算成世界方向）
#
# 左手 = 視角（畫面左側的圓）
#   ✊ 握拳（或食指）  手往左 / 右 = 畫面繞著手臂往左 / 右環繞；手往上 / 下 = 放大 / 縮小
#   🖐 張開手          放開
#
# 雙手張開舉高（手掌高過畫面 home_raise_y）維持 home_hold_sec 秒 = 手臂回原位
#
# 判斷不確定的手形（POSE_OTHER，例如拳頭轉了角度有兩根手指沒彎）一律「維持原狀」：
# 正在握的就繼續握、模式不變，不會一轉手就放開（之前「手臂動到一半停住」的主因）。
#
# 座標：一律用「已經左右鏡像過的畫面」的像素座標（x 向右、y 向下），
#       使用者看畫面就像照鏡子，右手出現在畫面右側。
# 測試：python -m pytest tests/test_mm_gesture_logic.py -q
# ============================================================

import math
from dataclasses import dataclass, field

import numpy as np

# MediaPipe Hands 21 個關鍵點的索引
WRIST = 0
PALM_IDX = (0, 5, 9, 13, 17)                       # 手腕 + 四根手指根部，平均起來是穩定的手掌中心
FINGERS = ((8, 6), (12, 10), (16, 14), (20, 18))   # (指尖, 第二指節) 食指/中指/無名指/小指

POSE_OPEN = "open"
POSE_FIST = "fist"
POSE_POINT = "point"      # 只伸食指
POSE_OTHER = "other"      # 判斷不確定

MODE_HORIZONTAL = "horizontal"   # 右手握拳：前後左右
MODE_VERTICAL = "vertical"       # 右手食指：升降


@dataclass
class Hand:
    """一隻手的偵測結果。landmarks 是鏡像後畫面上的像素座標 (21, 2)"""
    landmarks: np.ndarray
    label: str = ""        # "Left" / "Right"（鏡像後的畫面，mediapipe 的標籤就對應真實的手）
    score: float = 1.0


def synthetic_hand(center, scale=60.0, pose=POSE_OPEN, label=""):
    """造一隻假的手（像素座標）：手腕在下、手指朝上。滑鼠測試模式與單元測試用。
    scale = 手腕到中指根部的距離（像素）；pose = open / fist / point"""
    c = np.asarray(center, dtype=float)
    pts = np.zeros((21, 2))
    pts[0] = (0.0, 0.0)                                       # 手腕
    pts[1:5] = [(-0.35, -0.2), (-0.6, -0.45), (-0.8, -0.65), (-0.95, -0.85)]   # 大拇指
    bases = (-0.35, -0.1, 0.12, 0.33)                          # 四指根部的 x
    for k, bx in enumerate(bases):
        mcp = 5 + 4 * k
        pts[mcp] = (bx, -1.0)
        curled = pose == POSE_FIST or (pose == POSE_POINT and k > 0)
        if curled:
            pts[mcp + 1:mcp + 4] = [(bx, -1.25), (bx, -0.95), (bx, -0.75)]
        else:
            pts[mcp + 1:mcp + 4] = [(bx, -1.4), (bx, -1.7), (bx, -1.95)]
    pts = pts * scale
    pts -= pts[list(PALM_IDX)].mean(axis=0)                   # 讓手掌中心落在 center
    return Hand(landmarks=pts + c, label=label)


def palm_center(lm):
    return np.asarray(lm, dtype=float)[list(PALM_IDX)].mean(axis=0)


def hand_scale(lm):
    """手腕到中指根部的距離（像素）"""
    lm = np.asarray(lm, dtype=float)
    return float(np.linalg.norm(lm[9] - lm[WRIST])) + 1e-6


def extended_fingers(lm, ratio=1.15):
    """(食指, 中指, 無名指, 小指) 是否伸直：指尖離手腕比第二指節離手腕遠 ratio 倍以上。
    不看大拇指（大拇指最不穩，比 1 的時候伸不伸都可以）"""
    lm = np.asarray(lm, dtype=float)
    w = lm[WRIST]
    return tuple(bool(np.linalg.norm(lm[tip] - w) > ratio * np.linalg.norm(lm[pip] - w))
                 for tip, pip in FINGERS)


def count_extended_fingers(lm, ratio=1.15):
    return sum(extended_fingers(lm, ratio))


def classify_pose(lm):
    idx, mid, ring, pinky = extended_fingers(lm)
    n = idx + mid + ring + pinky
    if n >= 3:
        return POSE_OPEN
    if idx and not (mid or ring or pinky):
        return POSE_POINT
    if n == 0:
        return POSE_FIST
    return POSE_OTHER


class PoseDebouncer:
    """連續 frames 幀都判斷成同一個手形才切換，避免在邊界上一直跳"""

    def __init__(self, frames=3, initial=POSE_OPEN):
        self.frames = max(1, int(frames))
        self.state = initial
        self._cand = initial
        self._count = 0

    def reset(self, state=POSE_OPEN):
        self.state = state
        self._cand = state
        self._count = 0

    def update(self, pose):
        if pose == self.state:
            self._cand, self._count = pose, 0
        elif pose == self._cand:
            self._count += 1
            if self._count >= self.frames:
                self.state, self._count = pose, 0
        else:
            self._cand, self._count = pose, 1
            if self.frames <= 1:
                self.state, self._count = pose, 0
        return self.state


class OneEuroFilter:
    """One Euro filter（Casiez 2012）：手靜止時強力平滑去抖，快速移動時降低延遲。"""

    def __init__(self, min_cutoff=1.0, beta=0.02, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self._x = None
        self._dx = None
        self._t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, dtype=float)
        if self._x is None:
            self._x, self._dx, self._t = x, np.zeros_like(x), t
            return x
        dt = max(t - self._t, 1e-3)
        self._t = t
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self._dx))
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1 - a) * self._x
        return self._x


def shape_axis(v, deadzone, expo):
    """單軸：死區內輸出 0，死區外重新拉伸到 0~1，再套指數曲線（expo>1 中間更細、推到底一樣是 1）"""
    v = float(np.clip(v, -1.0, 1.0))
    m = abs(v)
    if m <= deadzone:
        return 0.0
    m = (m - deadzone) / (1.0 - deadzone)
    return math.copysign(m ** expo, v)


def shape_radial(vec, deadzone, expo):
    """二維搖桿：用向量長度做死區（斜推時不會比單軸先動），方向不變"""
    vec = np.asarray(vec, dtype=float)
    m = float(np.linalg.norm(vec))
    if m <= deadzone:
        return np.zeros(2)
    m_clip = min(m, 1.0)
    out_m = ((m_clip - deadzone) / (1.0 - deadzone)) ** expo
    return vec / m * out_m


@dataclass
class StickConfig:
    center: tuple = (0.75, 0.55)   # 圓心（畫面寬 / 高的比例）
    radius: float = 0.17           # 推到底的半徑（畫面高的比例）
    deadzone: float = 0.2
    expo: float = 1.6
    mode: str = "fixed"            # fixed：圓心固定在畫面上；anchor：握下去那一刻的位置就是圓心


@dataclass
class MapperConfig:
    arm: StickConfig = field(default_factory=lambda: StickConfig(center=(0.75, 0.55)))      # 右手
    camera: StickConfig = field(default_factory=lambda: StickConfig(center=(0.25, 0.55), expo=1.4))  # 左手
    assign: str = "side"           # side：畫面右半邊的手 = 右手；label：用 mediapipe 的左右手標籤
    pose_frames: int = 3           # 手形切換需要連續幾幀
    lost_grace_sec: float = 0.35   # 手短暫偵測不到時保留上一筆輸出多久（手動太快模糊、追丟一兩幀時不要停）
    home_hold_sec: float = 1.5     # 回原位手勢維持幾秒觸發
    home_raise_y: float = 0.35     # 雙手張開且手掌高過畫面這個比例才算「舉高」
    filter_min_cutoff: float = 1.5
    filter_beta: float = 0.01


@dataclass
class SideState:
    """一隻手（右手 = 手臂、左手 = 視角）的狀態，HUD 會拿來畫圖"""
    present: bool = False
    engaged: bool = False
    pose: str = POSE_OPEN
    mode: str = MODE_HORIZONTAL    # 右手才用：目前握著的是水平還是升降
    palm: np.ndarray = None        # 平滑後的手掌中心（像素）
    center: np.ndarray = None      # 圓心（像素）
    raw: np.ndarray = field(default_factory=lambda: np.zeros(2))     # 死區前的正規化偏移 (x 右+, y 上+)，畫 knob 用
    value: np.ndarray = field(default_factory=lambda: np.zeros(2))   # 最終輸出 (x, y)
    landmarks: np.ndarray = None
    last_seen: float = -1e9


@dataclass
class ControlOutput:
    jx: float = 0.0          # 手臂 右(+) / 左(-)
    jy: float = 0.0          # 手臂 前(+，遠離鏡頭) / 後(-)
    jz: float = 0.0          # 手臂 上升(+) / 下降(-)
    cam_orbit: float = 0.0   # 視角 往右環繞(+) / 往左(-)
    cam_zoom: float = 0.0    # 視角 放大(+，拉近) / 縮小(-)
    active: bool = False     # 右手握著（手臂在控制）
    cam_active: bool = False # 左手握著（視角在控制）
    arm_mode: str = None     # 右手握著時：MODE_HORIZONTAL / MODE_VERTICAL
    home_progress: float = 0.0
    event: str = None        # "home" 或 None


def assign_hands(hands, frame_w, mode="side"):
    """把偵測到的手分配給 right（手臂）/ left（視角），每邊最多一隻。
    side 模式：手掌在畫面右半 -> right；兩隻手時較靠右的給 right、另一隻給 left。
    label 模式：照 mediapipe 標籤，同標籤衝突時退回 side 規則。"""
    out = {"right": None, "left": None}
    if not hands:
        return out
    hands = sorted(hands, key=lambda h: -h.score)[:2]
    if mode == "label":
        labels = [h.label for h in hands]
        if len(hands) == 1 and labels[0] in ("Left", "Right"):
            out[labels[0].lower()] = hands[0]
            return out
        if len(hands) == 2 and set(labels) == {"Left", "Right"}:
            for h in hands:
                out[h.label.lower()] = h
            return out
    xs = [palm_center(h.landmarks)[0] for h in hands]
    if len(hands) == 1:
        out["right" if xs[0] >= frame_w / 2 else "left"] = hands[0]
    else:
        i_r = int(np.argmax(xs))
        out["right"], out["left"] = hands[i_r], hands[1 - i_r]
    return out


class GestureMapper:
    """每幀呼叫 update(hands, w, h, t)，回傳 ControlOutput；right / left 是給 HUD 畫的狀態"""

    def __init__(self, cfg=None):
        self.cfg = cfg or MapperConfig()
        self.right = SideState()
        self.left = SideState()
        self._filters = {s: OneEuroFilter(self.cfg.filter_min_cutoff, self.cfg.filter_beta)
                         for s in ("right", "left")}
        self._pose = {s: PoseDebouncer(self.cfg.pose_frames) for s in ("right", "left")}
        self._home_t0 = None
        self._home_fired = False

    def stick_cfg(self, side):
        return self.cfg.arm if side == "right" else self.cfg.camera

    def _fixed_center(self, side, w, h):
        cx, cy = self.stick_cfg(side).center
        return np.array([cx * w, cy * h])

    def _release(self, st):
        st.engaged = False
        st.value, st.raw = np.zeros(2), np.zeros(2)

    def _update_side(self, side, hand, w, h, t):
        st = getattr(self, side)
        cfg = self.stick_cfg(side)

        if hand is None:
            if st.present and t - st.last_seen <= self.cfg.lost_grace_sec:
                return st                         # 短暫掉偵測：沿用上一幀
            st.present = False
            st.landmarks = None
            self._release(st)
            self._filters[side].reset()
            self._pose[side].reset(POSE_OPEN)
            if cfg.mode == "anchor":
                st.center = None
            return st

        was_engaged, was_mode = st.engaged, st.mode
        pose_now = classify_pose(hand.landmarks)
        if not st.present:
            self._pose[side].reset(pose_now)      # 手剛出現：直接採用當下手形，不用等 debounce
        st.present, st.last_seen, st.landmarks = True, t, hand.landmarks
        st.palm = self._filters[side](palm_center(hand.landmarks), t)
        st.pose = self._pose[side].update(pose_now)

        # 握 / 放：張開 = 放開；握拳、食指 = 握住；不確定 = 維持原狀
        if st.pose == POSE_OPEN:
            st.engaged = False
        elif st.pose in (POSE_FIST, POSE_POINT):
            st.engaged = True
        # 右手的軸模式：握拳 = 水平、食指 = 升降；不確定 = 維持原模式
        if side == "right" and st.engaged:
            if st.pose == POSE_FIST:
                st.mode = MODE_HORIZONTAL
            elif st.pose == POSE_POINT:
                st.mode = MODE_VERTICAL

        if cfg.mode == "anchor":
            if st.engaged and (not was_engaged or st.mode != was_mode or st.center is None):
                st.center = st.palm.copy()        # 剛握下去 / 換模式：此刻的位置就是圓心
        else:
            st.center = self._fixed_center(side, w, h)

        if not st.engaged or st.center is None:
            self._release(st)
            return st

        off = (st.palm - st.center) / (cfg.radius * h)
        off = np.array([off[0], -off[1]])         # 畫面 y 向下 -> 往上推 = 正
        if side == "right" and st.mode == MODE_VERTICAL:
            v = float(np.clip(off[1], -1.0, 1.0))      # 升降只看高度
            st.raw = np.array([0.0, v])
            st.value = np.array([0.0, shape_axis(v, cfg.deadzone, cfg.expo)])
        else:
            m = float(np.linalg.norm(off))
            st.raw = off / m if m > 1.0 else off
            st.value = shape_radial(st.raw, cfg.deadzone, cfg.expo)
        return st

    def home_gesture_text(self):
        return "雙手張開舉高"

    def _home_pose(self, h):
        r, l = self.right, self.left
        if not (r.present and l.present):
            return False
        y_max = self.cfg.home_raise_y * h
        return (r.pose == POSE_OPEN and l.pose == POSE_OPEN
                and r.palm[1] < y_max and l.palm[1] < y_max)

    def _update_home(self, t, h):
        if not self._home_pose(h):
            self._home_t0, self._home_fired = None, False
            return 0.0, None
        if self._home_t0 is None:
            self._home_t0 = t
        prog = min((t - self._home_t0) / self.cfg.home_hold_sec, 1.0)
        if prog >= 1.0 and not self._home_fired:
            self._home_fired = True                # 一直維持不會連發，放開再做一次才會再觸發
            return prog, "home"
        return prog, None

    def update(self, hands, w, h, t):
        sides = assign_hands(hands, w, self.cfg.assign)
        r = self._update_side("right", sides["right"], w, h, t)
        l = self._update_side("left", sides["left"], w, h, t)
        prog, event = self._update_home(t, h)
        out = ControlOutput(
            cam_orbit=float(l.value[0]), cam_zoom=float(l.value[1]),
            active=r.engaged, cam_active=l.engaged,
            arm_mode=r.mode if r.engaged else None,
            home_progress=prog, event=event,
        )
        if r.engaged and r.mode == MODE_VERTICAL:
            out.jz = float(r.value[1])
        else:
            out.jx, out.jy = float(r.value[0]), float(r.value[1])
        return out
