# ============================================================
# PS5 手把模式（gesture_controller.py --source gamepad）：手勢不好操控的人用手把玩
#
#   右搖桿            手臂 前 / 後 / 左 / 右（推多少走多快）
#   R2 / L2           手臂 上 / 下（按多深走多快）
#   ✕                 夾爪合起來（夾）
#   ○                 夾爪張開（放）
#   左搖桿            視角：左右 = 環繞、上下 = 放大 / 縮小
#   OPTIONS           同空白鍵：開始一局 / 換下一位 / 暫停
#   △                 手臂回原位（同 H）
#   □                 視角回預設（同 C）
#   CREATE            手勢 <-> 手把 切換（同 J；用相機玩的時候，遊戲中隨時可以換）
#   PS 鍵             顯示 / 關閉問卷 QR code（同 S）
#   夾到禮物、得分時手把震動（RUMBLE；只在用手把玩的時候）
#
# 送給 Isaac 的指令跟手勢的「搖桿模式」一模一樣（clutch + vel + grip + grasp），Isaac 端不用改。
# 讀手把用 pygame 的 SDL GameController：Windows / Linux 的 PS5、PS4、Xbox 手把按鍵位置都一樣
# （Xbox：A = ✕、B = ○、X = □、Y = △、Menu = OPTIONS）。
# ============================================================

import os
import time
from dataclasses import dataclass, field

import numpy as np

from gesture_logic import JAWS, ControlOutput

STICK_DEADZONE = 0.15       # 搖桿放開時不會剛好是 0：這個範圍內當成沒推
TRIGGER_DEADZONE = 0.08
STICK_EXPO = 1.6            # 輕推走得慢、推到底才全速：小動作比較好對準
GRIP_CLOSED = {j: (1.0, 0.5) for j in JAWS}     # 同手勢 simple 模式的「握拳」（根部彎到底、末節一半）
# 震動：音效 cue -> (左邊低頻馬達, 右邊高頻馬達, 毫秒)，馬達 0~1（cue 見 sound_fx.GameCues）
RUMBLE = {"grab": (0.35, 0.85, 160),     # 夾到：清脆的「喀」
          "score": (0.9, 0.5, 450)}      # 得分：比較重、比較長的「咚」
RECONNECT_SEC = 1.0         # 沒接手把時每秒找一次

# 手把按鍵 -> 鍵盤按鍵（交給 gesture_controller 原本的按鍵處理）
BUTTON_KEYS = {"options": " ", "triangle": "h", "square": "c", "create": "j", "ps": "s"}
TOGGLE_KEY = "j"            # 手勢 <-> 手把 切換
GRASP_CLOSED = 0.35         # 同 Isaac 端 MY_ASSIST_CLOSE：手勢握到這麼緊 = 夾著（換成手把時維持夾著）


@dataclass
class PadState:
    """一次讀到的手把狀態：搖桿 -1~1（y 往下推 = +，同 SDL），扳機 0~1，buttons = 目前按著的鍵"""
    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    l2: float = 0.0
    r2: float = 0.0
    buttons: frozenset = field(default_factory=frozenset)


def shape_stick(x, y, deadzone=STICK_DEADZONE, expo=STICK_EXPO):
    """圓形死區 + 指數曲線：回傳 (x, y)，長度 0~1"""
    v = np.array([x, y], dtype=float)
    n = float(np.linalg.norm(v))
    if n <= deadzone:
        return np.zeros(2)
    m = min((n - deadzone) / (1.0 - deadzone), 1.0) ** expo
    return v / n * m


def shape_trigger(t, deadzone=TRIGGER_DEADZONE):
    t = float(np.clip(t, 0.0, 1.0))
    return 0.0 if t <= deadzone else (t - deadzone) / (1.0 - deadzone)


class PadControl:
    """手把狀態 -> ControlOutput（跟 GestureMapper.update 輸出同一種東西）"""

    def __init__(self, rate_speed=0.18):
        self.rate_speed = rate_speed
        self.clutch_id = 1
        self.closed = False
        self._virtual = np.zeros(3)
        self._held = frozenset()

    def open_gripper(self):
        self.closed = False

    def begin(self, other_clutch_id, grasp):
        """從手勢換成手把：用新的 clutch_id（Isaac 端重新定錨，手臂不會跳），夾爪維持手勢當下的狀態
        （夾著東西換過來不會掉）"""
        self.clutch_id = max(self.clutch_id, other_clutch_id) + 1
        self._virtual = np.zeros(3)
        self.closed = grasp >= GRASP_CLOSED

    def update(self, state, dt):
        """回傳 (ControlOutput, 這一次新按下去的鍵盤按鍵 list)。state = None：手把沒接 -> 手臂停住"""
        if state is None:
            self._held = frozenset()
            return ControlOutput(clutch=False, clutch_id=self.clutch_id), []
        pressed = state.buttons - self._held
        self._held = state.buttons
        if "cross" in pressed:
            self.closed = True
        if "circle" in pressed:
            self.closed = False
        keys = [BUTTON_KEYS[b] for b in sorted(pressed) if b in BUTTON_KEYS]

        right, back = shape_stick(state.rx, state.ry)
        up = shape_trigger(state.r2) - shape_trigger(state.l2)
        vel = np.array([right, up, -back]) * self.rate_speed      # (右, 上, 前)：搖桿往上推 = 前
        self._virtual = self._virtual + vel * dt
        out = ControlOutput(clutch=True, clutch_id=self.clutch_id, hand=self._virtual.copy(),
                            arm_vel=vel, arm_rate=True)
        out.grip = {j: np.array(GRIP_CLOSED[j] if self.closed else (0.0, 0.0)) for j in JAWS}
        out.grasp = 1.0 if self.closed else 0.0
        orbit, zoom = shape_stick(state.lx, state.ly)
        out.cam_orbit, out.cam_zoom = float(orbit), float(-zoom)  # 左搖桿往上推 = 放大
        return out, keys


_BUTTON_NAMES = {           # SDL GameController 的按鍵 -> PS5 名稱
    "CONTROLLER_BUTTON_A": "cross", "CONTROLLER_BUTTON_B": "circle",
    "CONTROLLER_BUTTON_X": "square", "CONTROLLER_BUTTON_Y": "triangle",
    "CONTROLLER_BUTTON_START": "options", "CONTROLLER_BUTTON_BACK": "create", "CONTROLLER_BUTTON_GUIDE": "ps",
    "CONTROLLER_BUTTON_LEFTSHOULDER": "l1", "CONTROLLER_BUTTON_RIGHTSHOULDER": "r1",
}


class PadReader:
    """用 pygame 讀第一支手把；拔掉 / 晚一點才接上都可以（每秒找一次）"""

    def __init__(self):
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        # SDL 預設會搶走 Ctrl+C / SIGTERM（變成它自己的 QUIT 事件），程式就關不掉了
        os.environ.setdefault("SDL_NO_SIGNAL_HANDLERS", "1")
        try:
            import pygame
            from pygame._sdl2 import controller
        except ImportError as exc:
            raise RuntimeError("PS5 手把模式需要 pygame：pip install pygame") from exc
        self.pg, self.ctl = pygame, controller
        pygame.joystick.init()                  # 只開手把：不要 pygame.init()（會連聲音 / 視窗一起開）
        controller.init()
        self.pad = None
        self.name = None
        self._last_try = -1e9
        self._buttons = {name: getattr(pygame, sdl) for sdl, name in _BUTTON_NAMES.items()}

    def _connect(self):
        now = time.monotonic()
        if now - self._last_try < RECONNECT_SEC:
            return
        self._last_try = now
        for i in range(self.ctl.get_count()):
            if self.ctl.is_controller(i):
                self.pad = self.ctl.Controller(i)
                self.name = self.ctl.name_forindex(i) or "手把"
                print(f"[手把] 已連線：{self.name}")
                return

    def read(self):
        """回傳 PadState；沒接手把回傳 None"""
        self.ctl.update()                       # 讀最新的按鍵 / 搖桿，也會偵測剛接上的手把
        if self.pad is not None and not self.pad.attached():
            print("[手把] 斷線")
            self.pad, self.name = None, None
        if self.pad is None:
            self._connect()
            if self.pad is None:
                return None
        pg, p = self.pg, self.pad

        def axis(a):
            return max(-1.0, p.get_axis(a) / 32767.0)

        return PadState(lx=axis(pg.CONTROLLER_AXIS_LEFTX), ly=axis(pg.CONTROLLER_AXIS_LEFTY),
                        rx=axis(pg.CONTROLLER_AXIS_RIGHTX), ry=axis(pg.CONTROLLER_AXIS_RIGHTY),
                        l2=axis(pg.CONTROLLER_AXIS_TRIGGERLEFT), r2=axis(pg.CONTROLLER_AXIS_TRIGGERRIGHT),
                        buttons=frozenset(n for n, b in self._buttons.items() if p.get_button(b)))

    def rumble(self, cue):
        """依 RUMBLE 震動一下；沒接手把 / 這個 cue 不震 / 手把不能震動都不做事，回傳有沒有震"""
        effect = RUMBLE.get(cue)
        if self.pad is None or effect is None:
            return False
        low, high, ms = effect
        try:
            return bool(self.pad.rumble(low, high, ms))
        except Exception:
            return False

    def close(self):
        try:
            self.ctl.quit()
            self.pg.joystick.quit()
        except Exception:
            pass


LEGEND = (
    ("右搖桿", "手臂 前後左右"),
    ("R2 / L2", "手臂 上 / 下"),
    ("× / ○", "夾爪 合 / 開"),
    ("左搖桿", "視角 環繞 / 放大縮小"),
    ("OPTIONS", "開始 / 下一位 / 暫停"),
    ("△ / □", "手臂回原位 / 視角回預設"),
    ("PS / S", "問卷 QR code"),
    ("CREATE / J", "換回手勢"),
)


def legend_frame(text, width, height, connected_name, can_switch=True):
    """手把模式不用鏡頭畫面：畫一張深色底的操作說明，當成「相機畫面」交給 HUD。
    can_switch = False：沒有相機（--source gamepad），不顯示「換回手勢」"""
    img = np.full((height, width, 3), (34, 28, 24), dtype=np.uint8)
    s = height / 720.0
    cx = width // 2
    text.put(img, "PS5 手把模式", (cx, int(150 * s)), 40 * s, (240, 240, 240), "cm", weight="regular")
    status = f"已連線：{connected_name}" if connected_name else "請接上手把（USB 或藍牙）"
    text.put(img, status, (cx, int(200 * s)), 22 * s, (120, 220, 140) if connected_name else (90, 170, 250), "cm")
    for i, (k, v) in enumerate(LEGEND if can_switch else LEGEND[:-1]):
        y = int((265 + i * 50) * s)
        text.put(img, k, (cx - int(20 * s), y), 26 * s, (180, 210, 240), "rm", weight="regular")
        text.put(img, v, (cx + int(20 * s), y), 26 * s, (235, 235, 235), "lm")
    return img
