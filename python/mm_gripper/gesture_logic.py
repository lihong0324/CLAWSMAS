# ============================================================
# 手勢 -> 控制數值的純邏輯（只依賴 numpy + hand_geometry，不碰相機 / 模型 / OpenCV，可離線測試）
#
# 右手 = 手臂位置 + 夾爪（一直在追蹤）
#   手臂有兩種控制方式（arm_mode）：
#     rate（預設，搖桿）：手離起點（回到預設位置那一刻的位置）越遠，手臂往那個方向移得越快；回到起點附近就停。
#                         手移出畫面、手臂停在下面，放回圓圈後往上推就會一直往上，不用一次一次「搬」回來
#     position（位置對應）：手移多少、手臂就移多少（倍率 gain，預設 0.7，有防抖死區）
#     左右 = 畫面左右、上下 = 畫面上下、前後 = 手靠近 / 遠離鏡頭
#     （深度：用手掌在畫面上的大小推算手到鏡頭的距離）
#     「前」= 手往鏡頭推 = 手臂往畫面裡走（遊戲相機的視角方向），跟 mm_class 一樣跟著視角轉
#   手指彎曲 -> 夾爪跟著彎（不受離合影響，左手張開時也照樣跟）
#     大拇指 -> C 爪、食指 -> B 爪、中指 -> A 爪（A/B 爪固定在三指 120° 對稱）
#     （程式 / 封包裡的 "A"、"B" 是食指、中指兩個通道，實際接到哪一爪由 Isaac 端的 MY_JAW_JOINTS 決定）
#     每根手指兩段：根部彎曲 -> 該爪的 _2 關節、中段 + 末段彎曲 -> 該爪的 _3 關節
#   右手追丟：手臂停住、夾爪維持最後姿態（夾著的東西不會掉）
#   握 / 放的時候手臂先停住：手指在彎（或剛變成 / 不再是握拳）的那一下，手掌在畫面上的位置 / 大小會跟著變
#     （錄影實測：握拳時手掌估計縮 15%，等於手往後退 13 cm），不停住的話手臂會在要夾的那一刻跑掉。
#     起點不動；停完如果是握拳，記下握拳讓手的位置偏了多少，之後握拳時補回來（張開就不補），
#     所以握著東西時手臂不會自己往後跑，張開後回到原本的起點就停
#   判斷成握拳（手形）就一定算「夾住」：校正時通常握得很緊，玩的時候輕輕握，手指彎曲度可能只到一半
#     （錄影實測：握拳時只算到 30%，到不了「握多緊才夾」35%）。夾爪怎麼彎還是照手指（夾爪曲線不變），
#     夾住之後 Isaac 端會讓夾爪合到碰到物體
#
# 預設位置：手離開畫面再回來，要先放回「預設位置」才重新生效——右手 = 畫面右邊中間、左手 = 左邊中間
#   （手是從畫面邊緣進來的，一進畫面就起算的話起點永遠在邊緣，那個方向就沒有空間可以移動）
#
# 左手 = 離合 + 視角
#   ✊ 握拳       離合：握著的時候右手才會帶動手臂；放開時手臂停住，右手可以移回中間再握
#   ☝ 只伸食指   視角：以比出食指那一刻的位置為中心，左右 = 環繞、上下 = 放大縮小（速度）
#   🖐 張開       不動作
#
# 手臂回原位：按 H（或畫面上的按鈕）。原本的「雙手張開舉高」手勢拿掉了（容易誤觸、小朋友也記不住）
#
# 比中指：畫面裡任何一隻手比中指超過 0.5 秒 -> 相機畫面中間跳「請勿對著螢幕比中指」（只提示，不影響操作）
#
# 座標：已左右鏡像的畫面像素（x 右、y 下）。測試：python -m pytest tests/test_mm_gripper_logic.py -q
# ============================================================

from collections import deque
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

import hand_geometry as hg
from hand_geometry import JAWS, Hand

POSE_OPEN = "open"
POSE_FIST = "fist"
POSE_POINT = "point"
POSE_OTHER = "other"

LEFT_IDLE = "idle"
LEFT_CLUTCH = "clutch"
LEFT_CAMERA = "camera"

_FINGER_TIPS = ((8, 6), (12, 10), (16, 14), (20, 18))   # (指尖, 第二指節) 食指/中指/無名指/小指
# 伸直的門檻（指尖到手腕 / 第二指節到手腕）。錄影實測大人：張開 1.31~1.35、握拳 0.57~0.71，
# 1.15 大約在「握拳 + 0.7 × (張開 - 握拳)」。手指比較短的人（小朋友）張開時比例比較小，校正時改用自己的值
EXTEND_RATIO = 1.15
EXTEND_SPLIT = 0.7              # 校正：門檻 = 握拳 + EXTEND_SPLIT × (張開 - 握拳)
EXTEND_RANGE = (1.0, 1.25)      # 校正出來的門檻限制在這個範圍
EXTEND_MIN_SPAN = 0.3           # 張開跟握拳的比例至少差這麼多才採用（不然維持原值）


# ------------------------------------------------------------
# 手形（左手離合 / 視角、回原位手勢用；只看 2D，兩種後端都適用）
# ------------------------------------------------------------
def finger_extension(lm):
    """(食指, 中指, 無名指, 小指) 的「指尖到手腕 / 第二指節到手腕」比例：伸直 > 1、彎起來 < 1"""
    p = np.asarray(lm, dtype=float)[:, :2]
    w = p[hg.WRIST]
    return np.array([np.linalg.norm(p[tip] - w) / max(np.linalg.norm(p[pip] - w), 1e-6) for tip, pip in _FINGER_TIPS])


def extended_fingers(lm, ratio=EXTEND_RATIO):
    """(食指, 中指, 無名指, 小指) 是否伸直：指尖離手腕比第二指節離手腕遠 ratio 倍以上
    ratio 可以是一個數字（四指共用）或四個數字（每指各自的門檻，校正量出來的）"""
    thr = np.broadcast_to(np.asarray(ratio, dtype=float), (4,))
    return tuple(bool(r > t) for r, t in zip(finger_extension(lm), thr))


def classify_pose(lm, ratio=EXTEND_RATIO):
    idx, mid, ring, pinky = extended_fingers(lm, ratio)
    n = idx + mid + ring + pinky
    if n >= 3:
        return POSE_OPEN
    if idx and not (mid or ring or pinky):
        return POSE_POINT
    if n == 0:
        return POSE_FIST
    return POSE_OTHER


# 比中指：中指伸直、食指 / 無名指 / 小指都明顯彎起來（比例低於這個值，握拳約 0.57~0.71），大拇指不管
RUDE_CURLED = 0.95
RUDE_HOLD_SEC = 0.5             # 持續這麼久才跳警告
RUDE_GRACE_SEC = 0.3            # 中間偵測斷掉這麼久以內不重新計時
RUDE_LINGER_SEC = 2.0           # 手放下之後警告再留這麼久


def is_middle_finger(lm, ratio=EXTEND_RATIO):
    idx, mid, ring, pinky = finger_extension(lm)
    mid_thr = np.broadcast_to(np.asarray(ratio, dtype=float), (4,))[1]
    return bool(mid > max(mid_thr, EXTEND_RATIO) and max(idx, ring, pinky) < RUDE_CURLED)


class RudeGestureMonitor:
    """任何一隻手比中指超過 RUDE_HOLD_SEC 秒 -> 警告（手放下後再留 RUDE_LINGER_SEC 秒）"""

    def __init__(self):
        self.reset()

    def reset(self):
        self._start = self._last = None
        self._until = -math.inf

    def update(self, seen, t):
        if seen:
            if self._start is None:
                self._start = t
            self._last = t
            if t - self._start >= RUDE_HOLD_SEC:
                self._until = t + RUDE_LINGER_SEC
        elif self._last is not None and t - self._last > RUDE_GRACE_SEC:
            self._start = self._last = None
        return t < self._until


class PoseDebouncer:
    """連續 frames 幀都判斷成同一個手形才切換，避免在邊界上一直跳"""

    def __init__(self, frames=3, initial=POSE_OPEN):
        self.frames = max(1, int(frames))
        self.reset(initial)

    def reset(self, state=POSE_OPEN):
        self.state, self._cand, self._count = state, state, 0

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


class TooFarMonitor:
    """一隻手「離鏡頭太遠」的提示：看每次偵測到的手在畫面上多大（手掌長度 / 畫面寬）。
    用偵測次數而不是時間去抖：手太遠時偵測本來就斷斷續續，沒偵測到的幀不算數（不會把提示取消）"""

    def __init__(self):
        self.on = False
        self._small = 0
        self._last_seen = None

    def reset(self):
        self.on, self._small, self._last_seen = False, 0, None

    def update(self, frac, t, cfg):
        """frac：這一幀偵測到的手掌長度 / 畫面寬；None = 這一幀沒偵測到"""
        if frac is None:
            if self._last_seen is not None and t - self._last_seen > cfg.far_hold_sec:
                self.reset()
            return self.on
        self._last_seen = t
        if frac < cfg.far_warn_frac:
            self._small += 1
            if self._small >= cfg.far_warn_frames:
                self.on = True
        elif frac > cfg.far_ok_frac:
            self.on, self._small = False, 0
        return self.on


class OneEuroFilter:
    """One Euro filter（Casiez 2012）：靜止時強力平滑去抖，快速移動時降低延遲"""

    def __init__(self, min_cutoff=1.0, beta=0.02, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self._x = self._dx = self._t = None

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


def _edges(v, edge):
    """0~1 的兩端各留 edge 的死區再拉伸回 0~1"""
    return np.clip((np.asarray(v, dtype=float) - edge) / max(1.0 - 2.0 * edge, 1e-6), 0.0, 1.0)


def shape_radial(vec, deadzone, expo):
    """二維搖桿：用向量長度做死區，方向不變"""
    vec = np.asarray(vec, dtype=float)
    m = float(np.linalg.norm(vec))
    if m <= deadzone:
        return np.zeros(2)
    out_m = ((min(m, 1.0) - deadzone) / (1.0 - deadzone)) ** expo
    return vec / m * out_m


# ------------------------------------------------------------
# 校正（每個人的手不一樣：張開 / 握拳時的角度、手掌寬長比、手指伸直的比例）
# ------------------------------------------------------------
CALIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib", "hand_calib.json")


@dataclass
class Calibration:
    ranges: dict = field(default_factory=lambda: json.loads(json.dumps(hg.DEFAULT_RANGES)))
    breadth_ratio: dict = field(default_factory=lambda: {"3d": 0.70, "2d": 0.70})
    # 手形判斷的伸直門檻（食指 / 中指 / 無名指 / 小指，只看 2D 所以兩種後端共用；左右手共用同一組）
    extend_ratio: list = field(default_factory=lambda: [EXTEND_RATIO] * 4)
    source: str = "default"

    def finger_range(self, kind, jaw):
        return self.ranges[kind][jaw]

    def to_json(self):
        return {"ranges": self.ranges, "breadth_ratio": self.breadth_ratio, "extend_ratio": self.extend_ratio}

    def save(self, path=CALIB_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path=CALIB_PATH):
        cal = cls()
        if not os.path.isfile(path):
            return cal
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for kind in ("3d", "2d"):
                for key, rng in (data.get("ranges", {}).get(kind) or {}).items():
                    if key in cal.ranges[kind]:
                        cal.ranges[kind][key] = rng
                if kind in data.get("breadth_ratio", {}):
                    cal.breadth_ratio[kind] = float(data["breadth_ratio"][kind])
            ext = data.get("extend_ratio")
            if isinstance(ext, list) and len(ext) == 4:
                cal.extend_ratio = [float(np.clip(v, *EXTEND_RANGE)) for v in ext]
            cal.source = path
        except (OSError, ValueError, TypeError) as e:
            print(f"[校正] 讀取 {path} 失敗（{e}），使用預設值")
        return cal


class CalibrationSession:
    """遊戲開始前（新手教學之前）自動跑一次，之後按 K 可以重做：依序擺兩個手勢，
    每個先準備 prep_sec 秒、再收集 capture_sec 秒的右手特徵（取中位數）。
    右手放進畫面上的圓圈才開始計時（update 的 in_zone）；中途離開圓圈超過 OUT_GRACE_SEC 秒，這一步從頭來
    每一步結束時檢查手勢對不對（張開那步要看到四指伸直、握拳那步要看到四指彎起），不對就重來那一步；
    結束後 report 列出每個特徵的量測值與是否採用，一個都沒採用就不存檔"""

    EXPECT = {"open": POSE_OPEN, "fist": POSE_FIST}
    # 檢查手勢對不對用的伸直門檻：張開那步放寬（指尖比第二指節遠就算），手指比較短的人
    # 用原本的門檻可能判斷不成張開，這一步就一直重來、量不到自己的值
    CHECK_RATIO = {"open": EXTEND_RANGE[0], "fist": EXTEND_RATIO}
    MAX_RETRY = 2
    OUT_GRACE_SEC = 0.4         # 手短暫晃出圓圈 / 偵測掉一兩幀不算離開

    STEPS = (
        ("open", "右手張開，掌心朝鏡頭"),
        ("fist", "右手握拳（大拇指往內包住）"),
    )
    SHORT = {"open": "手張開", "fist": "握拳"}
    LEFT_ZONE = "右手離開圓圈了，放回去再量一次"

    def __init__(self, calibration, kind, prep_sec=1.5, capture_sec=2.0):
        self.cal, self.kind = calibration, kind
        self.prep_sec, self.capture_sec = prep_sec, capture_sec
        self.step = 0
        self.t0 = None
        self.samples = {name: [] for name, _ in self.STEPS}
        self.done = False
        self.message = ""
        self.warning = ""                       # 這一步重來的原因（HUD 顯示）
        self.retries = 0
        self.report = []                        # 結束後的逐項結果（終端機印）
        self.pose_ok = None                     # 這一幀右手的手勢對不對（None = 沒看到右手；HUD 即時回饋）
        self._poses = []
        self._out_t = None

    @property
    def waiting(self):
        """還沒看到右手、還沒開始計時"""
        return self.t0 is None

    @property
    def instruction(self):
        return self.STEPS[min(self.step, len(self.STEPS) - 1)][1]

    @property
    def step_name(self):
        return self.STEPS[min(self.step, len(self.STEPS) - 1)][0]

    def view(self, t):
        """HUD 要畫的東西"""
        step, phase, progress = self.progress(t)
        total = self.prep_sec + self.capture_sec
        el = 0.0 if self.t0 is None else min(t - self.t0, total)
        return {"progress": (step, phase, progress), "instruction": self.instruction, "warning": self.warning,
                "waiting": self.waiting, "total": len(self.STEPS), "pose": self.step_name,
                "pose_text": self.SHORT[self.step_name], "pose_ok": self.pose_ok,
                "step_progress": el / total, "remaining": total - el}

    def progress(self, t):
        """(第幾步, 階段 'prep' / 'capture', 0~1)"""
        if self.t0 is None:
            return self.step, "prep", 0.0
        el = t - self.t0
        if el < self.prep_sec:
            return self.step, "prep", el / self.prep_sec
        return self.step, "capture", min((el - self.prep_sec) / self.capture_sec, 1.0)

    def update(self, hand, t, in_zone=True):
        """in_zone：右手掌心在畫面上的圓圈裡"""
        if self.done:
            return
        name = self.STEPS[self.step][0]
        self.pose_ok = None if hand is None else \
            classify_pose(hand.landmarks, self.CHECK_RATIO[name]) == self.EXPECT[name]
        if hand is None or not in_zone:
            # 還沒就位：等右手進圓圈再計時，不要直接判失敗；量到一半離開太久 = 這一步重來
            if self.t0 is not None:
                if self._out_t is None:
                    self._out_t = t
                if t - self._out_t > self.OUT_GRACE_SEC:
                    self.t0, self._out_t, self._poses = None, None, []
                    self.samples[name] = []
                    self.warning = self.LEFT_ZONE
            return
        self._out_t = None
        if self.t0 is None:
            self.t0 = t
            if self.warning == self.LEFT_ZONE:
                self.warning = ""
        el = t - self.t0
        if el >= self.prep_sec and hand is not None and not hand.hold_grip:   # 結合時只有 YOLO 的幀不採樣
            use_z = hand.has_z
            L, B = hg.palm_axes(hand.landmarks, use_z)
            feats = hg.finger_features(hand)
            self.samples[name].append({
                "feats": {j: list(feats[j]) for j in JAWS},
                "ratio": B / max(L, 1e-6),
                "ext": list(finger_extension(hand.landmarks)),
            })
            self._poses.append(classify_pose(hand.landmarks, self.CHECK_RATIO[name]))
        if el >= self.prep_sec + self.capture_sec:
            n = len(self._poses)
            ok_frac = self._poses.count(self.EXPECT[name]) / n if n else 0.0
            self._poses = []
            if (n < 5 or ok_frac < 0.6) and self.retries < self.MAX_RETRY:
                self.retries += 1
                self.samples[name] = []
                what = "張開" if name == "open" else "握拳"
                self.warning = (f"沒看到右手，再一次（第 {self.retries} 次重來）" if n < 5 else
                                f"只有 {ok_frac * 100:.0f}% 的畫面判斷成{what}，再一次（第 {self.retries} 次重來）")
                self.t0 = t
                return
            self.warning = ""
            self.retries = 0
            self.step += 1
            self.t0 = t
            if self.step >= len(self.STEPS):
                self._finish()

    def _median(self, name, getter):
        vals = [getter(s) for s in self.samples[name]]
        return float(np.median(vals)) if vals else None

    def _finish_extend(self):
        """手形判斷的伸直門檻：每根手指取「握拳 + EXTEND_SPLIT × (張開 - 握拳)」"""
        for k, label in enumerate(("食指", "中指", "無名指", "小指")):
            o = self._median("open", lambda s: s["ext"][k])
            c = self._median("fist", lambda s: s["ext"][k])
            old = self.cal.extend_ratio[k]
            if o - c < EXTEND_MIN_SPAN:
                self.report.append(f"  ✗ {label}伸直比例：張開 {o:.2f} / 握拳 {c:.2f}，差異太小"
                                   f"（至少要 {EXTEND_MIN_SPAN:.2f}），維持原值 {old:.2f}")
                continue
            thr = float(np.clip(c + EXTEND_SPLIT * (o - c), *EXTEND_RANGE))
            self.cal.extend_ratio[k] = thr
            self.report.append(f"  ✓ {label}伸直比例：張開 {o:.2f} / 握拳 {c:.2f} → 門檻 {thr:.2f}")

    def _finish(self):
        self.done = True
        notes = []
        if min(len(v) for v in self.samples.values()) < 5:
            self.message = "校正失敗：有某個步驟沒看到右手，維持原本的設定"
            return
        rng = self.cal.ranges[self.kind]
        names = {"A": "食指", "B": "中指", "C": "拇指"}
        parts = ("根部", "末節")
        new_rng, accepted = {}, 0
        for j in JAWS:
            new = []
            for k in range(2):
                o = self._median("open", lambda s: s["feats"][j][k])
                c = self._median("fist", lambda s: s["feats"][j][k])
                old = rng[j][k]
                label = f"{names[j]}{parts[k]}（{j}_{k + 2}）"
                # 張開跟握拳差太少（或方向跟預設相反）= 這個特徵沒量到，維持原值
                if (c - o) * (old[1] - old[0]) < 0:
                    new.append(tuple(old))
                    notes.append(label)
                    self.report.append(f"  ✗ {label}：張開 {o:.2f} → 握拳 {c:.2f}，方向相反，維持原值 {old}")
                elif abs(c - o) < 0.25 * abs(old[1] - old[0]):
                    new.append(tuple(old))
                    notes.append(label)
                    self.report.append(f"  ✗ {label}：張開 {o:.2f} → 握拳 {c:.2f}，差異太小"
                                       f"（至少要 {0.25 * abs(old[1] - old[0]):.2f}），維持原值 {old}")
                else:
                    new.append((o, c))
                    accepted += 1
                    self.report.append(f"  ✓ {label}：張開 {o:.2f} → 握拳 {c:.2f}")
            new_rng[j] = tuple(new)
        if accepted == 0:
            self.message = "校正失敗：每根手指的張開 / 握拳都分不出來，沒有存檔（手勢做明顯一點再按 K）"
            return
        rng.update(new_rng)
        self.cal.breadth_ratio[self.kind] = float(np.clip(self._median("open", lambda s: s["ratio"]), 0.4, 1.2))
        self._finish_extend()
        self.cal.source = "calibrated"
        self.message = (f"校正完成 {accepted}/6" + (f"（{len(notes)} 項維持原值，詳見終端機）" if notes else ""))


# ------------------------------------------------------------
# 設定 / 狀態 / 輸出
# ------------------------------------------------------------
@dataclass
class MapperConfig:
    hfov_deg: float = 70.0          # 相機水平視角（手機主鏡頭大多 65~75°）
    palm_m: float = 0.09            # 手腕到中指根部的實際長度 (m)，只影響整體倍率
    gain_xy: float = 0.7            # 手移 1 cm -> 手臂移 gain cm（左右 / 上下）；執行中按 - / = 調整
    gain_depth: float = 0.7         # 前後（深度估計比較抖，可以單獨調）
    gain_range: tuple = (0.2, 4.0)
    # 防抖死區（手的位置，倍率之前）：位置變化小於這個值不輸出，手的自然顫動不會傳到手臂。
    # 手掌大小推的深度比較抖，前後的死區給大一點
    deadband_xy_m: float = 0.004
    deadband_depth_m: float = 0.010
    depth_invert: bool = False      # True：手往後拉（遠離鏡頭）= 手臂往前
    assign: str = "track"           # track：延續上一幀的左右手（預設）；side：畫面右半 = 右手；label：模型的左右手標籤
    max_hands: int = 3              # 模型最多找幾隻手（> 2：旁邊有別人的手時，自己的手不會被擠掉）
    pose_frames: int = 3
    lost_grace_sec: float = 0.3     # 手短暫偵測不到時沿用上一幀多久
    jump_reanchor_m: float = 0.15   # 右手位置一幀跳超過這麼多（追錯手 / 誤偵測）-> 重新定錨，手臂不會跟著跳
    kp_conf_min: float = 0.35       # YOLO：該指關鍵點信心值低於這個 -> 這一爪維持上一個值
    grip_edge: float = 0.08         # 彎曲度兩端的死區：手張開一定是 0、握緊一定是 1（不會殘留一點點彎）
    # 手指彎曲 -> 夾爪的曲線（次方）：> 1 時手指只彎一點夾爪幾乎不動，握到底照樣是 1。
    # 2.0：手指彎 30% -> 夾爪 9%、50% -> 25%、70% -> 49%（實測 1 = 線性時 0~30% 太敏感；預設照現場調好的值）。simple 模式不套
    grip_expo: float = 2.0
    # 夾爪模式：fingers = 每根手指分別控制一爪（兩段關節）；simple = 只分「握拳 = 夾、張開 = 放」，三爪一起
    # （給小朋友玩：手指半彎、不小心動到都不會讓夾爪半開半合）。simple 用食指 + 中指的彎曲度判斷，
    # 中間留一段緩衝：>= simple_close 才夾、<= simple_open 才放
    grip_mode: str = "fingers"
    # 手臂什麼時候跟著右手：one_hand = 右手在畫面裡就跟（移出畫面再放回預設位置 = 重新起算）；
    # left_fist = 左手握拳才跟（雙手離合，可以把右手移回中間繼續）
    clutch_mode: str = "left_fist"
    # 手臂控制方式：rate = 搖桿（手離起點越遠移得越快，回到起點附近就停）；position = 位置對應（手移多少就跟多少）
    arm_mode: str = "rate"
    # 搖桿的靈敏度（預設照現場在專業模式調好的值）。速度 0.22 + expo 1.5 + 平滑 0.10 太靈敏、手臂一直走走停停
    rate_speed: float = 0.18        # 搖桿推到底時手臂的速度 (m/s)；Isaac 端 MY_MAX_SPEED 是上限
    rate_full_m: float = 0.10       # 手離起點這麼遠 = 推到底 (m)
    rate_deadzone_m: float = 0.025  # 左右上下的死區 (m)：手離起點這麼近，手臂不動（專業模式「左右上下緩衝」）
    # 前後的死區 / 推到底的距離（專業模式「前後緩衝」）
    rate_deadzone_depth_m: float = 0.04
    rate_full_depth_m: float = 0.16
    rate_expo: float = 1.8          # > 1：剛推出死區時很慢，方便微調
    # 搖桿推到底的距離不超過畫面裡剩下的空間：起點離畫面上下左右邊（扣掉手指 / 手腕的長度）不到 rate_full_m 時，
    # 那個方向提早推到底。不然坐得近 / 筆電鏡頭時，要推到底手就出了畫面（手指被切掉、追丟）-> 手臂停住，
    # 手臂看起來「放不下去 / 拉不起來」。邊界用手掌長度的倍數：上面要留手指、下面要留手腕、左右留手掌寬
    rate_fit_frame: bool = True
    rate_edge_top: float = 1.0
    rate_edge_bottom: float = 0.6
    rate_edge_side: float = 0.6
    rate_min_span_m: float = 0.03   # 推到底的距離最少比死區多這麼多（空間再小也要能分快慢）
    simple_close: float = 0.55
    simple_open: float = 0.30
    # 握 / 放時手臂停住：食指 + 中指的彎曲度變化超過每秒 grip_freeze_rate，或手形變成 / 不再是握拳，
    # 之後 grip_freeze_sec 秒內手臂不動（手掌大小的濾波會慢半拍才穩定，所以多停一下）
    # 握拳的偏移從偵測到之前 grip_freeze_lookback 秒的位置算起（手指的濾波會慢幾幀才看出在握）。grip_freeze_sec = 0：關掉
    grip_freeze_rate: float = 2.0
    grip_freeze_sec: float = 0.6
    grip_freeze_lookback: float = 0.2
    fist_grasp: float = 0.6         # 判斷成握拳時送給 Isaac 的「握多緊」至少這麼多（>= 握多緊才夾 就會夾）
    # 預設位置（畫面寬 / 高的比例）：手不見之後再回來，手掌中心要先進到這個圓圈裡才重新生效
    # （右手 = 手臂開始跟、左手 = 握拳 / 比食指開始有作用），起點就固定在右邊中間 / 左邊中間
    home_zone: bool = True
    home_right: tuple = (0.70, 0.50)
    home_left: tuple = (0.30, 0.50)
    home_radius: float = 0.16       # 圓圈半徑（畫面高的比例）
    home_dwell_sec: float = 0.20    # 手掌要在圓圈裡停這麼久才算回到預設位置（只是路過不算）
    # 延續追蹤的範圍（畫面寬的比例）：下一幀離上一幀位置超過這麼遠的手不是同一隻。畫面裡有第三隻手、
    # 或正在控制的手不見時，別的手不能頂替它繼續控制手臂
    track_gate: float = 0.18
    # 手太遠提示：手掌長度（手腕到中指根部）/ 畫面寬低於 far_warn_frac 連續 far_warn_frames 次偵測 -> 提示「靠近一點」，
    # 高於 far_ok_frac 才取消。MediaPipe 的手掌偵測把整張畫面縮成固定大小再找，所以門檻跟解析度無關；
    # robustness_test.py 實測（縮小錄影）：左手（大多握拳，本來就比右手小）0.041 時還找得到 98%、0.033 時剩 40%；
    # 右手 0.03~0.04 時 92%、再小就掉到 30% 以下。門檻 0.05 時找到率還有 99.5% 就一直提示，太早。
    # 手因為太遠而不見之後，提示多留 far_hold_sec 秒（這時候最需要知道為什麼抓不到）
    far_warn_frac: float = 0.04
    far_ok_frac: float = 0.045
    far_warn_frames: int = 5
    far_hold_sec: float = 5.0
    pos_min_cutoff: float = 1.2
    pos_beta: float = 0.02
    size_min_cutoff: float = 0.6    # 手掌大小（深度）濾得比較重：1 像素誤差 ≈ 幾 mm 深度
    size_beta: float = 0.01
    grip_min_cutoff: float = 2.0
    grip_beta: float = 0.3
    # 大拇指（C 爪）的彎曲度估得比較抖（錄影重播：末段每幀跳 1.3%、其他手指 0.1~0.3%），濾得重一點
    grip_min_cutoff_thumb: float = 0.8
    # 夾爪防抖死區（濾波之後）：變化小於這個值不輸出，跟手的位置的死區一樣只推超出的部分；兩端（0 / 1）直接到底
    grip_deadband: float = 0.02
    grip_deadband_thumb: float = 0.05
    cam_radius: float = 0.15        # 左手視角搖桿推到底的距離（畫面高的比例）
    cam_deadzone: float = 0.2
    cam_expo: float = 1.4


@dataclass
class RightState:
    present: bool = False
    landmarks: np.ndarray = None
    has_z: bool = False
    pose: str = POSE_OPEN
    palm_px: np.ndarray = None      # 平滑後的手掌中心（像素）
    palm_size: float = 0.0          # 平滑後的手掌大小（像素）
    pos_cam: np.ndarray = None      # 相機座標 (m)，經過防抖死區
    pos_raw: np.ndarray = None      # 相機座標 (m)，死區之前
    features: dict = None
    grip: dict = field(default_factory=lambda: {j: np.zeros(2) for j in JAWS})
    last_seen: float = -1e9
    jumped: bool = False
    grip_closed: bool = False       # simple 模式：目前是夾還是放
    ready: bool = False             # 回到預設位置（右邊中間）了沒；手不見就重設
    dwell: float = 0.0              # 在預設位置圓圈裡停留的進度 0~1（HUD 畫進度環）
    dwell_t0: float = None


@dataclass
class LeftState:
    present: bool = False
    landmarks: np.ndarray = None
    pose: str = POSE_OPEN
    mode: str = LEFT_IDLE
    palm: np.ndarray = None
    center: np.ndarray = None
    raw: np.ndarray = field(default_factory=lambda: np.zeros(2))
    value: np.ndarray = field(default_factory=lambda: np.zeros(2))
    last_seen: float = -1e9
    ready: bool = False             # 回到預設位置（左邊中間）了沒；手不見就重設
    dwell: float = 0.0
    dwell_t0: float = None


@dataclass
class ControlOutput:
    clutch: bool = False
    clutch_id: int = 0
    hand: np.ndarray = field(default_factory=lambda: np.zeros(3))   # (右, 上, 前) m，已乘增益（搖桿模式 = 速度的積分）
    arm_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))  # 搖桿模式：手臂速度 (右, 上, 前) m/s
    arm_rate: bool = False          # 這一幀是搖桿模式（送 arm_vel 給 Isaac 端直接照速度走）
    grip: dict = None
    grasp: float = 0.0              # 食指 + 中指實際彎了多少（不套夾爪曲線），Isaac 端判斷「夾住」用
    cam_orbit: float = 0.0
    cam_zoom: float = 0.0
    waiting_right: bool = False     # 左手握著，但右手不在畫面裡
    too_far: bool = False           # 手在畫面上太小（離鏡頭太遠），快要抓不到了
    rude: bool = False              # 有手比中指超過 0.5 秒：畫面中間跳「請勿對著螢幕比中指」


# ------------------------------------------------------------
# 左右手分配
# ------------------------------------------------------------
def _dedupe(hands, frame_w, frac=0.05):
    """同一隻手被偵測成兩個結果（位置幾乎重疊）時只留分數高的那個。輸入要先照分數排序"""
    keep, centers = [], []
    for h in hands:
        c = hg.palm_center(h.landmarks)
        if all(np.linalg.norm(c - k) > frac * frame_w for k in centers):
            keep.append(h)
            centers.append(c)
    return keep


def assign_hands(hands, frame_w, mode="track", prev=None, anchors=None, gate=0.18):
    """從畫面上所有的手（可以超過兩隻：旁邊的人、誤偵測）挑出右手 / 左手，回傳 {"right": Hand|None, "left": Hand|None}
    track：prev 有位置的那一邊 = 正在追蹤的手，只接受離上一幀位置 gate × 畫面寬以內、最近的那一隻；
           找不到就是 None（別的手不能頂替）。prev 沒有位置的那一邊從剩下的手裡挑：
             有 anchors（預設位置）-> 離自己的預設位置比較近的手裡面，最靠近預設位置的那一隻
             沒有 anchors          -> 在自己那半邊畫面的手裡面，分數最高的那一隻
    side：不看歷史，畫面右半 = 右手。label：模型的左右手標籤（分不出來時退回上面的做法）。"""
    out = {"right": None, "left": None}
    hands = _dedupe(sorted(hands, key=lambda h: -h.score), frame_w)
    if not hands:
        return out
    if mode == "label":
        labels = [h.label for h in hands]
        if len(hands) == 1 and labels[0] in ("Left", "Right"):
            out[labels[0].lower()] = hands[0]
            return out
        if len(hands) == 2 and set(labels) == {"Left", "Right"}:
            for h in hands:
                out[h.label.lower()] = h
            return out
    palms = [hg.palm_center(h.landmarks) for h in hands]
    prev = (prev or {}) if mode == "track" else {}
    used = set()

    # 1. 正在追蹤的手：延續上一幀（兩邊搶同一隻時，近的那一邊優先）
    tracked = [side for side in ("right", "left") if prev.get(side) is not None]
    near = sorted((float(np.linalg.norm(palms[i] - prev[side])), side, i)
                  for side in tracked for i in range(len(hands)))
    for d, side, i in near:
        if d <= gate * frame_w and out[side] is None and i not in used:
            out[side] = hands[i]
            used.add(i)

    # 2. 還沒有在追蹤的那一邊：從剩下的手裡挑（只挑在自己那一邊的手，別人的手不會被拿來湊數）
    for side in ("right", "left"):
        if side in tracked:
            continue
        other = "left" if side == "right" else "right"
        best, best_key = None, None
        for i in range(len(hands)):
            if i in used:
                continue
            if anchors is not None:
                d_own = float(np.linalg.norm(palms[i] - anchors[side]))
                if d_own > float(np.linalg.norm(palms[i] - anchors[other])):
                    continue
                key = d_own
            else:
                if (palms[i][0] >= frame_w / 2) != (side == "right"):
                    continue
                key = -hands[i].score
            if best is None or key < best_key:
                best, best_key = i, key
        if best is not None:
            out[side] = hands[best]
            used.add(best)
    return out


# ------------------------------------------------------------
# 主邏輯
# ------------------------------------------------------------
class GestureMapper:
    def __init__(self, cfg=None, calibration=None):
        self.cfg = cfg or MapperConfig()
        self.cal = calibration or Calibration()
        self.right = RightState()
        self.left = LeftState()
        c = self.cfg
        self._f_palm = OneEuroFilter(c.pos_min_cutoff, c.pos_beta)
        self._f_size = OneEuroFilter(c.size_min_cutoff, c.size_beta)
        self._f_grip = {j: OneEuroFilter(c.grip_min_cutoff_thumb if j == "C" else c.grip_min_cutoff, c.grip_beta)
                        for j in JAWS}
        self._f_left = OneEuroFilter(1.5, 0.01)
        self._pose = {s: PoseDebouncer(c.pose_frames) for s in ("right", "left")}
        self._far = {s: TooFarMonitor() for s in ("right", "left")}
        self._rude = RudeGestureMonitor()
        self.clutch_on = False
        self.clutch_id = 0
        self.anchor = None
        self.anchor_px = None           # 起點的手掌中心（像素）：算畫面裡還剩多少空間（rate_fit_frame）
        self.grip_locked = False
        self.right_hand = None
        self._virtual = np.zeros(3)     # 搖桿模式：速度積分出來的位移（照位置對應的協定送給 Isaac）
        self._virtual_id = None
        self._t_prev = None
        self.frozen = False             # 這一幀手臂因為握 / 放停住
        self._freeze_until = -math.inf
        self._grip_prev = None          # 上一幀 (食指 + 中指彎曲度, 手形, 手的位置)
        self._pos_hist = deque()        # 最近 grip_freeze_lookback 秒 (時間, 補償過的手的位置)
        self._freeze_ref = None         # 這次握 / 放開始前手的位置（補償過的）
        self.fist_offset = None         # 握拳時手的位置要補多少（握拳讓手掌看起來變小、中心偏移）

    # ---- 外部操作（鍵盤）----
    def open_gripper(self):
        """夾爪張開（右手在畫面裡時下一幀又會跟著手指）"""
        for j in JAWS:
            self.right.grip[j] = np.zeros(2)
            self._f_grip[j].reset()
        self.right.grip_closed = False

    def toggle_grip_lock(self):
        self.grip_locked = not self.grip_locked
        return self.grip_locked

    def scale_gain(self, factor):
        """倍率乘上 factor（左右上下、前後一起）。離合中改倍率會讓輸出跳一下，所以順便重新定錨"""
        lo, hi = self.cfg.gain_range
        self.cfg.gain_xy = float(np.clip(self.cfg.gain_xy * factor, lo, hi))
        self.cfg.gain_depth = float(np.clip(self.cfg.gain_depth * factor, lo, hi))
        if self.clutch_on and self.right.pos_cam is not None:
            self.clutch_id += 1
            self._set_anchor(self.hand_pos())
        return self.cfg.gain_xy, self.cfg.gain_depth

    def set_gain(self, gain_xy=None, gain_depth=None):
        """直接設定倍率（專業模式的參數面板用）。跟 scale_gain 一樣會重新定錨，手臂不會跳"""
        lo, hi = self.cfg.gain_range
        if gain_xy is not None:
            self.cfg.gain_xy = float(np.clip(gain_xy, lo, hi))
        if gain_depth is not None:
            self.cfg.gain_depth = float(np.clip(gain_depth, lo, hi))
        self.reanchor()

    def reanchor(self):
        """以手現在的位置當新的起點（換倍率 / 換控制方式時用，手臂不會跳）"""
        if self.clutch_on and self.right.pos_cam is not None:
            self.clutch_id += 1
            self._set_anchor(self.hand_pos())

    def _set_anchor(self, pos):
        self.anchor = pos.copy()
        r = self.right
        self.anchor_px = None if r.palm_px is None else np.array(r.palm_px, dtype=float)

    def reset_clutch(self):
        self.clutch_on = False

    def home(self):
        """回原位（H）：手臂停住，右手要先放回預設位置才重新開始。
        不重設的話搖桿起點還是舊的：手臂一回到原位又馬上被帶走"""
        self.clutch_on = False
        self.right.ready, self.right.dwell, self.right.dwell_t0 = False, 0.0, None

    def recenter_hands(self):
        """雙手回預設位置（B）：左右手都當成剛離開畫面——手臂停在原地，右手 / 左手要各自放回
        右邊中間 / 左邊中間的圓圈才重新生效。也會重新挑哪一隻是左手、哪一隻是右手（追錯手時用）"""
        self.clutch_on = False
        r = self.right
        self._f_palm.reset()
        self._f_size.reset()
        self._pose["right"].reset(POSE_OPEN)
        r.present, r.landmarks, r.palm_px, r.pos_raw, r.pos_cam = False, None, None, None, None
        r.ready, r.dwell, r.dwell_t0 = False, 0.0, None
        lft = self.left
        self._f_left.reset()
        self._pose["left"].reset(POSE_OPEN)
        lft.present, lft.landmarks, lft.palm, lft.mode = False, None, None, LEFT_IDLE
        lft.ready, lft.dwell, lft.dwell_t0 = False, 0.0, None
        lft.raw, lft.value, lft.center = np.zeros(2), np.zeros(2), None

    def home_px(self, side, w, h):
        """(預設位置的像素座標, 圓圈半徑)"""
        fx, fy = self.cfg.home_right if side == "right" else self.cfg.home_left
        return np.array([fx * w, fy * h]), self.cfg.home_radius * h

    def _update_ready(self, st, side, palm, w, h, t):
        """手掌中心在預設位置的圓圈裡停滿 home_dwell_sec 才算回來（只是路過不算）"""
        if st.ready:
            return
        if not self.cfg.home_zone:
            st.ready = True
            return
        center, radius = self.home_px(side, w, h)
        if np.linalg.norm(np.asarray(palm, dtype=float) - center) > radius:
            st.dwell, st.dwell_t0 = 0.0, None
            return
        if st.dwell_t0 is None:
            st.dwell_t0 = t
        st.dwell = min((t - st.dwell_t0) / max(self.cfg.home_dwell_sec, 1e-6), 1.0)
        if st.dwell >= 1.0:
            st.ready = True

    # ---- 右手 ----
    def _update_right(self, hand, w, h, t):
        st, c = self.right, self.cfg
        st.jumped = False
        if hand is None:
            if st.present and t - st.last_seen <= c.lost_grace_sec:
                return
            if st.present:
                self._f_palm.reset()
                self._f_size.reset()
                self._pose["right"].reset(POSE_OPEN)
            st.present, st.landmarks, st.pos_raw, st.pos_cam = False, None, None, None
            st.ready, st.dwell, st.dwell_t0 = False, 0.0, None
            return

        kind = "3d" if hand.has_z else "2d"
        lm = hand.landmarks
        pose_now = classify_pose(lm, self.cal.extend_ratio)
        if not st.present:
            self._pose["right"].reset(pose_now)
        st.present, st.last_seen, st.landmarks, st.has_z = True, t, lm, hand.has_z
        st.pose = self._pose["right"].update(pose_now)

        size_raw = hg.palm_size_px(lm, use_z=hand.has_z, breadth_ratio=self.cal.breadth_ratio[kind])
        palm_raw = hg.palm_center(lm)
        if not st.ready and st.palm_px is not None and np.linalg.norm(palm_raw - st.palm_px) > c.track_gate * w:
            self._f_palm.reset()                     # 還沒回到預設位置時換了一隻手：不要把兩隻手的位置平滑在一起
            self._f_size.reset()
            st.pos_raw = st.pos_cam = None
            st.dwell, st.dwell_t0 = 0.0, None
        st.palm_px = self._f_palm(palm_raw, t)
        st.palm_size = float(self._f_size(size_raw, t))
        self._update_ready(st, "right", st.palm_px, w, h, t)
        pos = hg.hand_position_cam(st.palm_px, st.palm_size, w, h, c.hfov_deg, c.palm_m)
        # 一幀跳太多（追錯手 / 誤偵測）-> 重新定錨，手臂不會跟著跳
        if st.pos_raw is not None and np.linalg.norm(pos - st.pos_raw) > c.jump_reanchor_m:
            st.jumped = True
        st.pos_raw = pos
        band = np.array([c.deadband_xy_m, c.deadband_xy_m, c.deadband_depth_m])
        if st.pos_cam is None or st.jumped:
            st.pos_cam = pos.copy()
        else:
            d = pos - st.pos_cam                     # 防抖死區：只有超出死區的部分才往前推
            st.pos_cam = st.pos_cam + np.sign(d) * np.maximum(np.abs(d) - band, 0.0)

        # 夾爪：每一爪 (根部, 末段)
        feats = hg.finger_features(hand, None if hand.has_z else hg.palm_size_px(lm, False, self.cal.breadth_ratio["2d"]))
        st.features = feats
        if not self.grip_locked and not hand.hold_grip:     # 結合時只有 YOLO 的幀：夾爪維持上一幀
            for j in JAWS:
                if hand.kp_conf is not None and \
                        float(np.min(hand.kp_conf[list(hg.FINGER_OF_JAW[j])])) < c.kp_conf_min:
                    continue                         # 這根手指被擋住 / 看不清楚：維持上一個值
                r2, r3 = self.cal.finger_range(kind, j)
                v = _edges(np.array([hg.normalize(feats[j][0], r2), hg.normalize(feats[j][1], r3)]), c.grip_edge)
                if c.grip_mode != "simple":
                    v = v ** c.grip_expo
                f = np.clip(self._f_grip[j](v, t), 0.0, 1.0)
                band = c.grip_deadband_thumb if j == "C" else c.grip_deadband
                d = f - st.grip[j]
                g = st.grip[j] + np.sign(d) * np.maximum(np.abs(d) - band, 0.0)
                st.grip[j] = np.where(f <= band, 0.0, np.where(f >= 1.0 - band, 1.0, g))
            if c.grip_mode == "simple":
                self._simple_grip(st)

    def _simple_grip(self, st):
        """握拳 = 夾、張開 = 放（三爪一起）。用食指 + 中指的彎曲度，加上手形判斷，中間留緩衝避免來回跳"""
        c = self.cfg
        curl = float(np.mean([st.grip["A"], st.grip["B"]]))
        if not st.grip_closed and (st.pose == POSE_FIST or curl >= c.simple_close):
            st.grip_closed = True
        elif st.grip_closed and (st.pose == POSE_OPEN or curl <= c.simple_open):
            st.grip_closed = False
        full = np.array([1.0, 0.5]) if st.grip_closed else np.zeros(2)
        for j in JAWS:
            st.grip[j] = full.copy()

    # ---- 左手 ----
    def _update_left(self, hand, w, h, t):
        st, c = self.left, self.cfg
        if hand is None:
            if st.present and t - st.last_seen <= c.lost_grace_sec:
                return
            st.present, st.landmarks, st.mode, st.ready = False, None, LEFT_IDLE, False
            st.dwell, st.dwell_t0 = 0.0, None
            st.raw, st.value, st.center = np.zeros(2), np.zeros(2), None
            self._f_left.reset()
            self._pose["left"].reset(POSE_OPEN)
            return
        pose_now = classify_pose(hand.landmarks, self.cal.extend_ratio)
        if not st.present:
            self._pose["left"].reset(pose_now)
        st.present, st.last_seen, st.landmarks = True, t, hand.landmarks
        palm_raw = hg.palm_center(hand.landmarks)
        if not st.ready and st.palm is not None and np.linalg.norm(palm_raw - st.palm) > c.track_gate * w:
            self._f_left.reset()
            st.dwell, st.dwell_t0 = 0.0, None
        st.palm = self._f_left(palm_raw, t)
        st.pose = self._pose["left"].update(pose_now)
        self._update_ready(st, "left", st.palm, w, h, t)
        prev_mode = st.mode
        if not st.ready or st.pose == POSE_OPEN:     # 還沒回到預設位置：握拳 / 比食指都先不算
            st.mode = LEFT_IDLE
        elif st.pose == POSE_FIST:
            st.mode = LEFT_CLUTCH
        elif st.pose == POSE_POINT:
            st.mode = LEFT_CAMERA
        # POSE_OTHER：維持原本的模式（拳頭轉個角度不會突然放開離合）

        if st.mode == LEFT_CAMERA:
            if prev_mode != LEFT_CAMERA or st.center is None:
                st.center = st.palm.copy()          # 比出食指那一刻的位置就是搖桿中心
            off = (st.palm - st.center) / (c.cam_radius * h)
            off = np.array([off[0], -off[1]])
            m = float(np.linalg.norm(off))
            st.raw = off / m if m > 1.0 else off
            st.value = shape_radial(st.raw, c.cam_deadzone, c.cam_expo)
        else:
            st.center = None
            st.raw, st.value = np.zeros(2), np.zeros(2)

    def _prev_positions(self):
        """正在追蹤（已經回到預設位置）的手上一幀的位置。還沒回到預設位置的那一邊不鎖定，
        每一幀重新挑最靠近預設位置的手——旁邊有別人的手也不會卡住位置"""
        r, l = self.right, self.left
        return {"right": r.palm_px if r.present and r.ready else None,
                "left": l.palm if l.present and l.ready else None}

    def hand_size_frac(self, hand, w):
        """手在畫面上多大：2D 手掌長度（手掌轉動時用寬度撐著，同 palm_size_px）/ 畫面寬"""
        return hg.palm_size_px(hand.landmarks, use_z=False, breadth_ratio=self.cal.breadth_ratio["2d"]) / max(w, 1)

    def finger_curl(self):
        """食指 + 中指根部的彎曲度（把夾爪曲線還原回去）。夾爪曲線調多大，都是手指彎到一樣的程度就夾得住"""
        g = float(np.mean([self.right.grip["A"][0], self.right.grip["B"][0]]))
        if self.cfg.grip_mode != "simple" and self.cfg.grip_expo > 0:
            g = g ** (1.0 / self.cfg.grip_expo)
        return float(np.clip(g, 0.0, 1.0))

    def grasp_level(self):
        """送給 Isaac 判斷「夾住」的值：手指彎曲度；判斷成握拳時至少 fist_grasp（輕輕握也夾得起來）"""
        g = self.finger_curl()
        if self.right.present and self.right.pose == POSE_FIST:
            g = max(g, self.cfg.fist_grasp)
        return g

    def hand_pos(self, pos=None, pose=None):
        """右手位置（相機座標 m），握拳時補回握拳造成的偏移；起點、手臂移動都用這個"""
        r = self.right
        pos = r.pos_cam if pos is None else pos
        pose = r.pose if pose is None else pose
        if pos is None or pose != POSE_FIST or self.fist_offset is None:
            return pos
        return pos + self.fist_offset

    def _update_freeze(self, t, dt):
        """握 / 放的那一下手臂停住：手指彎曲度變化很快，或手形變成 / 不再是握拳。回傳這一幀要不要停。
        起點不動。停完時如果是握拳，記下這次握拳讓手的位置偏了多少（握之前 - 現在），之後握拳時補回來"""
        r, c = self.right, self.cfg
        cur = (self.finger_curl(), r.pose, None if r.pos_cam is None else r.pos_cam.copy())
        prev, self._grip_prev = self._grip_prev, cur
        hist = self._pos_hist
        if not r.present or prev is None or prev[2] is None or cur[2] is None or c.grip_freeze_sec <= 0:
            self._freeze_ref = None
            hist.clear()
            return False
        if self._freeze_ref is None:
            hist.append((t, self.hand_pos(prev[2], prev[1])))
            while len(hist) > 1 and hist[1][0] <= t - c.grip_freeze_lookback:
                hist.popleft()
        fast = dt > 0 and abs(cur[0] - prev[0]) / dt > c.grip_freeze_rate
        flip = cur[1] != prev[1] and POSE_FIST in (cur[1], prev[1])     # 握拳 <-> 其他手形
        if fast or flip:
            if self._freeze_ref is None:                # 這次握 / 放剛開始：記下開始前手在哪
                self._freeze_ref = hist[0][1]
                hist.clear()
            self._freeze_until = t + c.grip_freeze_sec
        if t < self._freeze_until:
            return True
        if self._freeze_ref is not None:
            if r.pose == POSE_FIST:
                self.fist_offset = self._freeze_ref - cur[2]
            self._freeze_ref = None
        return False

    def rate_room(self, w, h):
        """起點到畫面四邊還剩多少空間（公尺，扣掉手指 / 手腕 / 手掌寬）：{(軸, 正負號): 推到底的距離}。
        軸 0 = 右(+) / 左(-)，軸 1 = 上(+) / 下(-)。不知道起點 / 手掌大小 = {}（照 rate_full_m）"""
        c, r = self.cfg, self.right
        if not c.rate_fit_frame or self.anchor_px is None or not r.palm_size or w <= 0 or h <= 0:
            return {}
        m_per_px = c.palm_m / max(float(r.palm_size), 1e-6)         # 跟 hand_position_cam 同一個比例
        x, y, s = float(self.anchor_px[0]), float(self.anchor_px[1]), float(r.palm_size)
        room_px = {(0, 1): w - c.rate_edge_side * s - x, (0, -1): x - c.rate_edge_side * s,
                   (1, 1): y - c.rate_edge_top * s, (1, -1): h - c.rate_edge_bottom * s - y}
        lo = c.rate_deadzone_m + c.rate_min_span_m
        return {k: float(np.clip(v * m_per_px, lo, max(c.rate_full_m, lo))) for k, v in room_px.items()}

    def rate_offset(self, d, room=None):
        """手相對起點的位移 d（相機座標 m）-> 搖桿量 (右, 上, 前)，每軸 -1~1（已扣死區、套曲線）。
        room = rate_room() 的結果：那個方向推到底的距離（畫面空間不夠時比 rate_full_m 短）"""
        c = self.cfg
        room = room or {}
        fwd = d[2] if c.depth_invert else -d[2]
        out = np.zeros(3)
        for i, (v, dz, full) in enumerate(((d[0], c.rate_deadzone_m, c.rate_full_m),
                                           (-d[1], c.rate_deadzone_m, c.rate_full_m),
                                           (fwd, c.rate_deadzone_depth_m, max(c.rate_full_depth_m, c.rate_full_m)))):
            full = room.get((i, 1 if v >= 0 else -1), full)
            m = (abs(v) - dz) / max(full - dz, 1e-6)
            out[i] = math.copysign(min(m, 1.0) ** c.rate_expo, v) if m > 0 else 0.0
        return out

    def update(self, hands, w, h, t):
        dt = 0.0 if self._t_prev is None else float(np.clip(t - self._t_prev, 0.0, 0.2))
        self._t_prev = t
        anchors = None
        if self.cfg.home_zone:
            anchors = {side: self.home_px(side, w, h)[0] for side in ("right", "left")}
        sides = assign_hands(hands, w, self.cfg.assign, self._prev_positions(), anchors, self.cfg.track_gate)
        self.right_hand = sides["right"]            # 這一幀分配給右手的原始偵測（校正用）
        too_far = False
        for side, hand in sides.items():
            frac = None if hand is None else self.hand_size_frac(hand, w)
            too_far = self._far[side].update(frac, t, self.cfg) or too_far
        # 畫面裡任何一隻手都算（包括沒分配到左右手的第三隻手）
        rude = self._rude.update(any(is_middle_finger(hd.landmarks, self.cal.extend_ratio) for hd in hands), t)
        self._update_right(sides["right"], w, h, t)
        self._update_left(sides["left"], w, h, t)
        r, l, c = self.right, self.left, self.cfg

        # 離合：one_hand = 右手在畫面裡就跟；left_fist = 左手握拳 且 右手在畫面裡
        # （右手不見之後再回來，要先回到預設位置 r.ready 才開始跟，起點 = 右邊中間）
        want = True if c.clutch_mode == "one_hand" else (l.present and l.mode == LEFT_CLUTCH)
        can = want and r.present and r.pos_cam is not None and r.ready
        frozen = self._update_freeze(t, dt)
        pos = self.hand_pos()
        if can and (not self.clutch_on or r.jumped):
            self.clutch_id += 1                     # 新的起點：Isaac 端看到新 id 只記錄、不移動
            self._set_anchor(pos)
        self.clutch_on = can
        self.frozen = frozen and self.clutch_on

        out = ControlOutput(clutch=self.clutch_on, clutch_id=self.clutch_id,
                            waiting_right=c.clutch_mode != "one_hand" and want and not can, too_far=too_far,
                            rude=rude)
        if self.clutch_on and c.arm_mode == "rate":
            # 搖桿：速度積分成位移再送出去（Isaac 端照位置對應的方式跟），新的 clutch_id 從 0 開始
            if self._virtual_id != self.clutch_id:
                self._virtual_id, self._virtual = self.clutch_id, np.zeros(3)
            out.arm_vel = np.zeros(3) if self.frozen else \
                self.rate_offset(pos - self.anchor, self.rate_room(w, h)) * c.rate_speed
            out.arm_rate = True
            self._virtual = self._virtual + out.arm_vel * dt
            out.hand = self._virtual.copy()
        elif self.clutch_on:
            d = pos - self.anchor
            fwd = d[2] if c.depth_invert else -d[2]  # 手往鏡頭推（Z 變小）= 前
            out.hand = np.array([c.gain_xy * d[0], -c.gain_xy * d[1], c.gain_depth * fwd])
        out.grip = {j: r.grip[j].copy() for j in JAWS}
        out.grasp = self.grasp_level()
        if l.mode == LEFT_CAMERA:
            out.cam_orbit, out.cam_zoom = float(l.value[0]), float(l.value[1])
        return out


class VerticalStuckMonitor:
    """診斷「放不下去 / 拉不起來」：握著離合、手明顯在起點上面 / 下面超過 hold_sec 秒，手臂（Isaac 遙測的 tcp）
    上下卻沒動，就回傳一行說明卡在哪一段（印在終端機，之後看紀錄就知道原因）：
      手勢端送出的上下速度是 0（握 / 放的停頓、死區）/ Isaac 說到達邊界 / Isaac 的目標有動但手臂沒跟上 / 目標也沒動"""

    def __init__(self, hold_sec=1.0, min_move_m=0.01, cooldown_sec=5.0):
        self.hold_sec, self.min_move_m, self.cooldown_sec = hold_sec, min_move_m, cooldown_sec
        self._since, self._dir, self._z0, self._tz0 = None, 0, None, None
        self._last_report = -math.inf

    def update(self, t, clutch, up_offset_m, deadzone_m, vz_sent, frozen, telem):
        """up_offset_m = 手比起點高多少（m，負的 = 低）；vz_sent = 送給 Isaac 的上下速度；telem = Isaac 遙測或 None"""
        direction = 0
        if clutch and up_offset_m is not None and abs(up_offset_m) > deadzone_m + 0.01:
            direction = 1 if up_offset_m > 0 else -1
        tcp = (telem or {}).get("tcp")
        target = (telem or {}).get("target")
        if direction == 0 or tcp is None or target is None:
            self._since = None
            return None
        if self._since is None or direction != self._dir:
            self._since, self._dir, self._z0, self._tz0 = t, direction, float(tcp[2]), float(target[2])
            return None
        if t - self._since < self.hold_sec or t - self._last_report < self.cooldown_sec:
            return None
        moved = (float(tcp[2]) - self._z0) * direction
        if moved >= self.min_move_m:
            self._since, self._z0, self._tz0 = t, float(tcp[2]), float(target[2])   # 有在動：重新起算
            return None
        self._last_report = t
        self._since = None
        word = "往上" if direction > 0 else "往下"
        ws_min, ws_max = (telem.get("ws_min") or [None] * 3), (telem.get("ws_max") or [None] * 3)
        at_edge = (direction > 0 and ws_max[2] is not None and float(target[2]) >= ws_max[2] - 0.003) or \
                  (direction < 0 and ws_min[2] is not None and float(target[2]) <= ws_min[2] + 0.003)
        limit = bool((telem.get("limit") or [False] * 3)[2])
        lag = float(target[2]) - float(tcp[2])
        detail = (f"手比起點{'高' if direction > 0 else '低'} {abs(up_offset_m) * 100:.0f} cm，送出上下速度 {vz_sent:+.3f} m/s，"
                  f"手臂高度 {float(tcp[2]):.3f} m、目標 {float(target[2]):.3f} m、"
                  f"減速 {telem.get('slow', 1.0)}、夾著 {telem.get('attached')}")
        if at_edge:
            why = "手臂已經到最高 / 最低的位置（正常）"
        elif frozen or abs(vz_sent) < 1e-4:
            why = "手勢端送出的上下速度是 0（握 / 放手指時的停頓，或在死區裡）"
        elif limit:
            why = "Isaac 判斷到達邊界 / 手臂跟不上，停止推進"
        elif abs(lag) > 0.015:
            why = f"Isaac 的目標有動、手臂沒跟上（差 {lag * 100:.1f} cm：可能碰到東西或關節到極限）"
        else:
            why = "Isaac 的目標也沒動（速度可能被減速 / 擋掉）"
        return f"[診斷] 手{word}超過 {self.hold_sec:.0f} 秒，手臂沒動：{why}。{detail}"
