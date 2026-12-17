# ============================================================
# mm_gripper CLAWSMAS 手勢遙控夾爪遊戲—— 相機 / 手勢端主程式（conda 環境 mm_game，不是貼進 Isaac Sim）
#
#   DroidCam 畫面 -> MediaPipe 或 YOLO26 手部 21 點 -> 右手 = 手臂位置 + 夾爪、左手 = 離合 + 視角
#   -> UDP 指令 -> Isaac Sim（mm_gripper_isaac_control.py）  <- UDP 遙測（末端、夾爪、物體、分數）
#
# 執行：
#   python gesture_controller.py                                  # MediaPipe（預設），DroidCam 預設 IP
#   python gesture_controller.py --backend yolo                   # YOLO26（要先 train_yolo_hand.py）
#   python gesture_controller.py --backend fusion                 # YOLO26 + MediaPipe 結合
#   python gesture_controller.py --source 192.168.1.23 --gain 0.8   # 指定 DroidCam 手機（預設 auto：有 USB 攝影機就用它）
#   python gesture_controller.py --source usb                     # USB 網路攝影機（例如 Logitech C922）
#   python gesture_controller.py --source mouse                   # 沒有相機：滑鼠模擬
#   python gesture_controller.py --source gamepad                 # PS5 手把（不用相機，見 gamepad.py）
#
# 畫面模式：左上角的「遊玩 / 專業」按鈕（或按 P）切換。專業模式右邊多一欄參數面板，用滑鼠按 − / ＋ 調整
#           （夾取範圍、手臂靈敏度…），調過的值存在 calib/tuning.json
# 視窗按鍵：空白鍵 暫停   H 回原位（視角也重設）   C 重設視角   R 重新開始（分數 + 物體）   O 張開夾爪
#           G 鎖住 / 解鎖夾爪（搬運時手指亂動也不會鬆開）   K 校正手（張開 -> 握拳）
#           - / = 手臂倍率 ×0.8 / ×1.25（敏感度）   V 開始 / 停止錄影   M 切換鏡像   Q / Esc 離開
#           J 手勢 <-> PS5 手把（遊戲中隨時切換，手把的 CREATE 鍵也可以；見 gamepad.py）
#           S 顯示 / 關閉問卷 QR code（手把的 PS 鍵也可以；見 survey.py）
# ============================================================

import argparse
import random
import socket
import sys
import time

import os as _os
# Windows：OpenCV 用 Media Foundation 開鏡頭預設要等約 9 秒，關掉硬體轉換剩不到 1 秒（要在 import cv2 之前設）
_os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
import cv2
import numpy as np

import hand_geometry as hg
import mm_protocol as proto
from camera_source import DEFAULT_SOURCE, VideoRecorder
from sound_fx import GameCues, Sound
from display_layout import fit_aspect, parse_geometry
from gesture_logic import (CALIB_PATH, LEFT_CAMERA, LEFT_CLUTCH, Calibration, CalibrationSession, ControlOutput,
                           GestureMapper, MapperConfig, VerticalStuckMonitor)
from tuning import MODE_PRO, PAGES, Tuning, dance_view
from survey import SURVEY_DELAY_SEC, SURVEY_KEY, SurveyOverlay
from tutorial import Tutorial

WINDOW = "CLAWSMAS"      # 視窗標題會加上實際用的後端，例如「CLAWSMAS - MediaPipe」
SEND_PERIOD = 1.0 / proto.CMD_RATE_HZ
# 相機超過這麼久沒新畫面才放開離合。DroidCam 走 Wi-Fi 會時好時壞地卡幾百毫秒（camera_check.py：手機 Wi-Fi
# 省電時 ping 常跳到 100~300 ms）；卡住期間手臂本來就停在原地、心跳照送，所以不用太早放開（原本 0.6 秒，
# 實際錄影 102 秒裡放開了 29 次）。畫面恢復時手若已經移動很多，GestureMapper 的跳動偵測（15 cm）會重新定錨
CAMERA_STALE_SEC = 1.5
ISAAC_TIMEOUT_SEC = 2.0     # 這麼久沒收到 Isaac 遙測才算斷線
CAMERA_PAUSE_SEC = 0.3     # 超過這麼久沒新畫面算一次「卡頓」（統計 + 恢復時提示）
# 相機畫面比這個高度小（例如 DroidCam 640x480）就先放大再畫 HUD：直接在小畫面上寫字，
# 視窗拉大時字跟著被放大變糊，看不清楚
HUD_MIN_HEIGHT = 720


def parse_args():
    ap = argparse.ArgumentParser(description="手勢控制 Isaac Sim FR3 手臂 + 三指夾爪")
    ap.add_argument("--source", default=DEFAULT_SOURCE,
                    help=f"相機：auto / usb（USB 網路攝影機）/ 手機 IP[:埠] / 裝置編號 / /dev/videoN / 串流網址 / mouse / gamepad（PS5 手把），"
                         f"預設 {DEFAULT_SOURCE}（有 USB 網路攝影機就用它，沒有就用 DroidCam）")
    ap.add_argument("--reader", choices=("opencv", "mjpeg"), default="opencv",
                    help="網路串流的讀取方式：opencv（預設）/ mjpeg（自己讀 HTTP，camera_check.py 建議時用）")
    ap.add_argument("--backend", choices=("mediapipe", "yolo", "fusion"), default="mediapipe",
                    help="手部關鍵點模型：mediapipe（預設，有 z）/ yolo（YOLO26-pose，2D）/ fusion（兩個結合）")
    ap.add_argument("--yolo-weights", default=None, help="YOLO 手部權重（預設 models/yolo26n-hand.pt）")
    ap.add_argument("--yolo-conf", type=float, default=0.45)
    ap.add_argument("--yolo-imgsz", type=int, default=640)
    ap.add_argument("--host", default=proto.CMD_HOST, help="Isaac Sim 所在電腦的 IP")
    ap.add_argument("--port", type=int, default=proto.CMD_PORT)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--no-mirror", action="store_true", help="不要左右鏡像（相機在使用者背後時）")
    ap.add_argument("--assign", choices=("track", "side", "label"), default="track",
                    help="左右手分配：track 延續追蹤（預設）/ side 畫面左右半邊 / label 模型標籤（只有 MediaPipe 有）")
    ap.add_argument("--grip-mode", choices=("fingers", "simple"), default="fingers",
                    help="夾爪：fingers = 拇指 / 食指 / 中指分別控制三爪（預設）/ simple = 握拳夾、張開放")
    ap.add_argument("--two-hand", action="store_true",
                    help="雙手模式：左手握拳時右手才帶動手臂（預設是單手：右手在畫面裡就跟著動）")
    ap.add_argument("--arm-mode", choices=("rate", "position"), default=None,
                    help="手臂控制：rate 搖桿（手離起點越遠移得越快，回到起點就停）/ position 位置對應；預設 rate")
    ap.add_argument("--no-home-zone", action="store_true",
                    help="手回到畫面後不用先放回預設位置（右手 = 右邊中間、左手 = 左邊中間），一進畫面就生效")
    ap.add_argument("--gain", type=float, default=None, help="左右 / 上下的位置倍率（手移 1 cm -> 手臂移幾 cm），預設 0.7")
    ap.add_argument("--gain-depth", type=float, default=None, help="前後的位置倍率，預設 0.7")
    ap.add_argument("--depth-invert", action="store_true", help="手往後拉（遠離鏡頭）= 手臂往前")
    ap.add_argument("--hfov", type=float, default=None, help="相機水平視角（度），預設 70")
    ap.add_argument("--palm-cm", type=float, default=None, help="手腕到中指根部的長度 (cm)，預設 9")
    ap.add_argument("--mode", choices=("play", "pro"), default=None,
                    help="畫面模式：play 遊玩（只留必要的提示）/ pro 專業（全部數據 + 參數面板）；預設沿用上次的")
    ap.add_argument("--font", default=None, help="中文字型路徑（預設自動找 Noto Sans CJK）")
    ap.add_argument("--window-geometry", type=parse_geometry, default=None,
                    help="鏡頭視窗大小與位置，例如 1920x1080+1920+0；不影響相機解析度")
    ap.add_argument("--fullscreen", action="store_true", help="鏡頭與操作資訊全螢幕（F 切換）")
    ap.add_argument("--no-sound", action="store_true", help="不播背景音樂和音效")
    ap.add_argument("--ui", choices=("classic", "dashboard"), default="classic",
                    help="classic 原有 HUD / dashboard 雙螢幕明亮格線介面")
    return ap.parse_args()


def build_config(args, tuning=None):
    cfg = MapperConfig(assign=args.assign, depth_invert=args.depth_invert, grip_mode=args.grip_mode,
                       clutch_mode="left_fist" if args.two_hand else "one_hand",
                       # 滑鼠模式的「手」就在滑鼠的位置，沒有進出畫面的問題
                       home_zone=not (args.no_home_zone or args.source in ("mouse", "gamepad")))
    if tuning is not None:
        tuning.apply_local(cfg)             # 專業模式調過的值；下面命令列有指定的話以命令列為準
    if args.arm_mode is not None:
        cfg.arm_mode = args.arm_mode
    if args.gain is not None:
        cfg.gain_xy = args.gain
    if args.gain_depth is not None:
        cfg.gain_depth = args.gain_depth
    if args.hfov is not None:
        cfg.hfov_deg = args.hfov
    if args.palm_cm is not None:
        cfg.palm_m = args.palm_cm / 100.0
    if args.backend == "yolo" and cfg.assign == "label":
        print("[設定] YOLO 沒有左右手標籤，--assign label 改用 track")
        cfg.assign = "track"
    return cfg


class MouseHands:
    """--source mouse：沒有相機時用滑鼠模擬雙手（有 z，走跟 MediaPipe 一樣的 3D 路徑）
    滑鼠位置 = 右手位置；滾輪 或 [ / ] = 手靠近 / 遠離鏡頭（手掌變大 / 變小）
    按住左鍵 = 右手握起來（夾爪閉合）
    按住右鍵 = 左手握拳（離合）；右鍵 + Shift = 左手比食指（視角，不太好操作，主要測離合）"""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.pos = None
        self.scale = h * 0.14
        self.curl = 0.0
        self.grab = False
        self.clutch = False
        self.camera = False
        cv2.setMouseCallback(WINDOW, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            self.pos = (x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            self.grab = True
        elif event == cv2.EVENT_LBUTTONUP:
            self.grab = False
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.camera = bool(flags & cv2.EVENT_FLAG_SHIFTKEY)
            self.clutch = not self.camera
        elif event == cv2.EVENT_RBUTTONUP:
            self.clutch = self.camera = False
        elif event == cv2.EVENT_MOUSEWHEEL:
            self.zoom(1 if flags > 0 else -1)

    def zoom(self, d):
        self.scale = float(np.clip(self.scale * (1.06 ** d), self.h * 0.06, self.h * 0.30))

    def frame(self):
        img = np.full((self.h, self.w, 3), 40, np.uint8)
        cv2.putText(img, "MOUSE TEST MODE", (self.w // 2 - 170, self.h // 2 + 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (90, 90, 90), 2, cv2.LINE_AA)
        return img

    def hands(self, dt):
        self.curl = float(np.clip(self.curl + (1 if self.grab else -1) * dt * 2.0, 0.0, 1.0))
        out = []
        if self.pos is not None and 0 < self.pos[0] < self.w - 1 and 0 < self.pos[1] < self.h - 1:
            c = self.curl
            out.append(hg.synthetic_hand(self.pos, self.scale, curl={"A": (80 * c, 150 * c), "B": (80 * c, 150 * c)},
                                         thumb=(c, c),
                                         others_curl=(80 * c, 150 * c), label="Right"))
        lc = (self.w * 0.12, self.h * 0.55)
        if self.camera and self.pos is not None:
            lc = (self.w * 0.12 + (self.pos[0] / self.w - 0.5) * 200, self.h * 0.55 + (self.pos[1] / self.h - 0.5) * 200)
        if self.clutch or self.camera:
            fist = {"A": (85, 170) if self.clutch else (0, 0), "B": (85, 170)}
            out.append(hg.synthetic_hand(lc, self.h * 0.10, curl=fist, others_curl=(85, 170), label="Left"))
        return out


class IsaacLink:
    """UDP：送指令、收遙測（同一個 socket，非阻塞）"""

    def __init__(self, host, port):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.seq = 0
        self.sid = random.randrange(1, 2 ** 31)
        self.telem, self.telem_t = None, -1e9
        self.gaps = []                              # 遙測中斷超過 1 秒的長度（結束時印統計）
        self._event, self._event_id, self._event_t = None, 0, -1e9
        self.busy_t = -1e9                          # Isaac 說「另一個手勢程式在控制，不聽你的」的時間

    def fire(self, event):
        self._event_id += 1
        self._event, self._event_t = event, time.monotonic()
        print(f"[指令] {event}")

    def send(self, out, paused, params=None, tutorial=None, stage=None):
        now = time.monotonic()
        event = self._event if now - self._event_t < proto.EVENT_REPEAT_SEC else None
        self.seq += 1
        clutch = out.clutch and not paused
        msg = proto.make_cmd(self.seq, self.sid, clutch, out.clutch_id, out.hand if clutch else np.zeros(3),
                             None if paused else out.grip, 0.0 if paused else out.cam_orbit, 0.0 if paused else out.cam_zoom,
                             paused, event, self._event_id, params=params, grasp=None if paused else out.grasp,
                             vel=out.arm_vel if clutch and out.arm_rate else None, tutorial=tutorial,
                             stage=stage)
        try:
            self.sock.sendto(proto.encode(msg), self.addr)
        except OSError:
            pass                                   # Isaac 還沒開時可能回 ECONNREFUSED，忽略

    def poll(self):
        while True:
            try:
                data, _ = self.sock.recvfrom(65535)
            except (BlockingIOError, ConnectionRefusedError, OSError):
                break
            msg = proto.decode(data)
            if msg and msg.get("type") == "busy":
                if time.monotonic() - self.busy_t > 5.0:
                    print("[UDP] Isaac 正在聽另一個手勢程式（之前開的沒關？），這個程式的指令被忽略")
                self.busy_t = time.monotonic()
            elif msg and msg.get("type") == "telem":
                now = time.monotonic()
                if self.telem is not None and now - self.telem_t >= 1.0:
                    self.gaps.append(now - self.telem_t)
                    print(f"[UDP] Isaac 遙測中斷 {now - self.telem_t:.1f} 秒後恢復")
                self.telem, self.telem_t = msg, now

    @property
    def connected(self):
        # Isaac 偶爾卡一下（載入材質、視窗重繪）不要馬上顯示斷線；真的斷線 2 秒內就會知道
        return time.monotonic() - self.telem_t < ISAAC_TIMEOUT_SEC

    @property
    def busy(self):
        """Isaac 最近說它在聽另一個手勢程式"""
        return time.monotonic() - self.busy_t < ISAAC_TIMEOUT_SEC


def _windows_dpi_aware():
    """Windows 螢幕縮放（例如 150%）時，讓 OpenCV 視窗用實際像素，跟 Isaac / display_layout 的座標一致"""
    if sys.platform != "win32":
        return
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        ctypes.windll.user32.SetProcessDPIAware()


def letterbox(img, width, height):
    """在圖的上下（或左右）補邊，讓比例等於 width:height：全螢幕時 OpenCV 會把圖拉滿螢幕，
    先補成螢幕的比例就不會變形。回傳 (新圖, 左邊補了幾點, 上面補了幾點)"""
    h, w = img.shape[:2]
    if abs(w * height - h * width) <= max(width, height):     # 比例已經一樣
        return img, 0, 0
    if w * height > h * width:                                # 圖比螢幕寬：上下補
        new_h = round(w * height / width)
        top = (new_h - h) // 2
        return cv2.copyMakeBorder(img, top, new_h - h - top, 0, 0, cv2.BORDER_CONSTANT,
                                  value=img[0, 0].tolist()), 0, top
    new_w = round(h * width / height)
    left = (new_w - w) // 2
    return cv2.copyMakeBorder(img, 0, 0, left, new_w - w - left, cv2.BORDER_CONSTANT,
                              value=img[0, 0].tolist()), left, 0


def _fullscreen_size(args):
    """全螢幕的大小：有 --window-geometry 就是那個螢幕；Windows 沒指定時用主螢幕"""
    if args.window_geometry is not None:
        return args.window_geometry.width, args.window_geometry.height
    if sys.platform == "win32":
        import ctypes
        return ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
    return None


def main():
    _windows_dpi_aware()
    args = parse_args()
    tuning = Tuning()
    if args.mode is not None:
        tuning.mode = args.mode
    cfg = build_config(args, tuning)
    mirror = not args.no_mirror
    calibration = Calibration.load()
    print(f"[校正] {'使用 ' + CALIB_PATH if calibration.source != 'default' else '使用預設範圍（按 K 校正自己的手）'}")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)   # 拉視窗 / 全螢幕都不變形
    cv2.resizeWindow(WINDOW, args.width, args.height)
    fullscreen = args.fullscreen
    display_configured = False

    mouse = cam = tracker = pad_ctl = pad_reader = None
    use_pad = args.source == "gamepad"      # 目前用手把控制（用相機玩的時候 J / 手把 CREATE 隨時切換）
    backend_name = "滑鼠模擬"
    if args.source != "mouse":
        from gamepad import TOGGLE_KEY, PadControl, PadReader, legend_frame
        try:
            pad_reader = PadReader()
            pad_ctl = PadControl(cfg.rate_speed)
        except RuntimeError as exc:
            if use_pad:
                raise
            print(f"[手把] {exc}（不影響手勢操作）")
    if args.source == "mouse":
        mouse = MouseHands(args.width, args.height)
    elif use_pad:
        backend_name = "PS5 手把"
    else:
        from camera_source import CameraSource
        from hand_tracker import create_tracker
        tracker = create_tracker(args.backend, args.yolo_weights, args.yolo_conf, args.yolo_imgsz,
                                 max_hands=cfg.max_hands)
        backend_name = tracker.name
        cam = CameraSource(args.source, args.width, args.height, reader=args.reader)
        try:
            cam.start()
        except RuntimeError as exc:
            if args.ui != "dashboard":
                raise
            # 沒有第一幀也保留儀表板；不切換來源、不偽造相機影像。背景一直重試，接上相機就恢復
            cam.last_error = str(exc).split("\n", 1)[0] + "；接上相機後會自動連線"
            print(f"[相機] {exc}")
            cam.start_retry()
    kind = "3d" if (tracker is None or tracker.has_z) else "2d"
    try:
        cv2.setWindowTitle(WINDOW, f"{WINDOW} - {backend_name}")
    except cv2.error:
        pass

    if args.ui == "dashboard":
        from dashboard_hud import DashboardHud as Hud
    else:
        from hud import Hud
    hud = Hud(cfg, font_path=args.font)
    mapper = GestureMapper(cfg, calibration)
    survey = SurveyOverlay()
    survey_due = None           # 遊戲結束後自動顯示問卷的時間（monotonic）

    clicks = []                 # 滑鼠點到的 HUD 按鈕（下一圈處理）

    pad = [0, 0]                            # 全螢幕補邊的偏移：滑鼠座標要扣掉才對得到 HUD

    def on_mouse(event, x, y, flags, param):
        x, y = x - pad[0], y - pad[1]
        if event == cv2.EVENT_LBUTTONDOWN:
            action = hud.hit(x, y)
            if action is not None:
                clicks.append(action)
                return
        if mouse is not None:               # 滑鼠模式：其他的滑鼠動作 = 假手
            if args.ui == "dashboard":
                point = hud.camera_point(x, y)
                if point is None:
                    # 滑鼠移到側欄或黑邊即離開鏡頭；放開按鍵仍須解除抓握／離合。
                    mouse.pos = None
                    if event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
                        mouse._on_mouse(event, -1, -1, flags, param)
                    return
                x, y = point
            mouse._on_mouse(event, x, y, flags, param)

    cv2.setMouseCallback(WINDOW, on_mouse)
    link = IsaacLink(args.host, args.port)
    print(f"[UDP] 指令送往 {args.host}:{args.port}　後端 {backend_name}")

    paused = False
    last_fid, last_frame_t, last_send_t, last_loop_t = -1, time.monotonic(), 0.0, time.monotonic()
    out = ControlOutput()
    prev_clutch = False
    fps, fps_t, fps_n = 0.0, time.monotonic(), 0
    last_score = None
    flash, flash_until = None, 0.0
    notice, notice_until = None, 0.0
    frame = np.zeros((args.height, args.width, 3), dtype=np.uint8) if args.ui == "dashboard" else None
    last_draw_t = -1e9
    click_keys = []
    shown_shape = None          # 目前視窗裡那張圖的大小（切換模式時圖的寬度會變，視窗跟著調）
    stalled = False
    stall_gaps = []             # 這次使用期間每一次卡頓的長度（秒）
    session_t0 = time.monotonic()
    infer_ms = 0.0
    recorder = VideoRecorder()
    tutorial = Tutorial()
    default_cfg = build_config(args)        # 沒套存檔的設定 = 參數面板的「預設值」

    # 遊戲流程：按 K 校正手部 -> 新手教學 -> 按空白鍵開始一局（2 分鐘）-> 結果 -> 按空白鍵換下一位（回到校正）。
    # 校正 / 教學都可以跳過。stage：
    #   "calib" 等玩家按 K / 校正中，"tutorial" 教學中，"ready" 教學結束、等空白鍵，"play" 一局進行中，
    #   "result" 這一局結束、顯示結果。"calib" / "ready" / "result" 時手臂不動（跟暫停一樣）
    # 計時、計分在 Isaac 端（遙測 game.state：practice 練習 / playing 計時中 / finished 結束）
    stage = "play"
    calib = None
    result = None                           # 這一局的結果（Isaac 遙測 game.result）
    round_seen, round_t = False, 0.0        # 送出開始之後，Isaac 端回報計時中了沒有（沒有就再送一次）
    sound = Sound(enabled=not args.no_sound)
    cues = GameCues()
    isaac_space = None                      # Isaac 遙測裡的空白鍵次數（Isaac 視窗有焦點時按的空白鍵也算數）

    def start_tutorial():
        nonlocal stage
        stage = "tutorial"
        link.fire(proto.EVENT_RESET_GAME)   # 物體歸位、練習模式（遊戲中按 T 重看教學時停掉計時）
        tutorial.start(link.telem if link.connected else None)
        print("[教學] 開始新手教學（點「跳過教學」或按 T 跳過）")

    def toggle_calib():
        """K / 校正按鈕：沒在校正 = 開始；校正中 = 取消（開場時 = 跳過校正，接著教學）"""
        nonlocal calib
        if calib is None:
            calib = CalibrationSession(calibration, kind)
            print(f"[校正] 開始（{kind}）：{calib.instruction}")
        else:
            calib = None
            print("[校正] 跳過，用原本的設定" if stage == "calib" else "[校正] 取消")
            if stage == "calib":
                start_tutorial()

    def end_tutorial(reason):
        """教學完成 / 跳過：等玩家按空白鍵才開始遊戲。手臂回到初始角度、視角回到初始視角（跟 H 一樣），
        右手要先放回圓圈才重新起算"""
        nonlocal stage
        tutorial.stop()
        stage = "ready"
        link.fire(proto.EVENT_HOME)
        mapper.home()
        print(f"[教學] {reason}，手臂和視角回到初始位置，按空白鍵開始遊戲")

    def start_game():
        """物體放回原位、分數歸零，開始一局（教學時的分數不算）"""
        nonlocal stage, paused, result, round_seen, round_t, survey_due
        stage, paused, result = "play", False, None
        survey.hide()
        survey_due = None
        round_seen, round_t = False, time.monotonic()
        link.fire(proto.EVENT_START_GAME)
        print("[遊戲] 開始一局")

    def first_stage():
        """第一位 / 下一位玩家從校正開始；滑鼠模式的手是假的，不校正（校正結果會存檔，蓋掉真的手量出來的值）。
        手把模式沒有手可以校正，教學也是教手勢的：直接到「準備好了！」"""
        nonlocal stage, calib
        calib = None
        tutorial.stop()
        if use_pad:
            end_tutorial("手把模式不用校正和教學")
        elif mouse is None:
            stage = "calib"
            link.fire(proto.EVENT_RESET_GAME)
            print("[校正] 按 K 開始手部校正（點「跳過校正」跳過）")
        else:
            start_tutorial()

    def calib_in_zone(w, h):
        """校正時右手掌心在右邊圓圈裡（跟教學 / 遊戲的「右手放這裡」同一個圓圈）；
        量測中圓圈放寬一點，手稍微晃一下不會被判成離開"""
        r = mapper.right
        if not r.present or r.palm_px is None:
            return False
        center, radius = mapper.home_px("right", w, h)
        return bool(np.linalg.norm(r.palm_px - center) <= radius * (1.0 if calib.waiting else 1.35))

    def next_player():
        """結果畫面按「重新開始」：換下一位玩家，從校正重新走一次"""
        nonlocal result, survey_due
        result = None
        survey.hide()
        survey_due = None
        mapper.reset_clutch()
        print("[遊戲] 換下一位玩家")
        first_stage()

    stuck_diag = VerticalStuckMonitor()          # 「放不下去 / 拉不起來」時印出卡在哪一段
    pad_shown, pad_frame = "", None              # 手把模式：目前畫的操作說明是哪一支手把（"" = 還沒畫）

    def switch_control():
        """J / 手把 CREATE：手勢 <-> 手把。換的時候手臂停在原地、重新定錨（不會跳），
        換成手把時夾爪維持原狀（夾著的東西不會掉）；換回手勢時雙手要先放回圓圈（同 B）"""
        nonlocal use_pad, calib, notice, notice_until, last_frame_t, pad_shown
        now_ = time.monotonic()
        if not use_pad and pad_ctl is None:
            notice, notice_until = "手把模式需要 pygame（pip install pygame）", now_ + 3.0
            return
        if use_pad and cam is None:
            notice, notice_until = "沒有相機，只能用手把", now_ + 2.0
            return
        use_pad = not use_pad
        hud.hide_home_zones = use_pad
        if use_pad:
            pad_ctl.begin(mapper.clutch_id, out.grasp if out.grip is not None else 0.0)
            pad_shown = ""                          # 重畫操作說明
            if calib is not None or stage in ("calib", "tutorial"):
                calib = None
                end_tutorial("改用手把，跳過校正和教學")
            msg = "改用 PS5 手把（J / CREATE 換回手勢）" + ("" if pad_reader.name else "：請接上手把")
        else:
            mapper.clutch_id = max(mapper.clutch_id, pad_ctl.clutch_id)   # 下一次握住用新的 id：Isaac 重新定錨
            mapper.recenter_hands()
            last_frame_t = now_                     # 手把期間沒處理相機畫面，不要當成相機卡住
            msg = "改用手勢：右手、左手各放回圓圈"
        print(f"[控制] {msg}")
        notice, notice_until = msg, now_ + 3.0

    hud.hide_home_zones = use_pad
    first_stage()

    try:
        while True:
            now = time.monotonic()
            dt, last_loop_t = now - last_loop_t, now
            new_frame = False
            pad_state = pad_reader.read() if pad_reader is not None else None
            if mouse is not None:
                frame = mouse.frame()
                hands = mouse.hands(dt)
                new_frame = True
                time.sleep(1.0 / 60)
            elif use_pad:                           # 手把：不跑手部辨識（省 CPU），畫面換成操作說明
                if pad_reader.name != pad_shown:            # 操作說明只在接上 / 拔掉手把時重畫
                    pad_shown = pad_reader.name
                    pad_frame = legend_frame(hud.text, args.width, args.height, pad_shown, can_switch=cam is not None)
                frame = pad_frame
                hands = []
                new_frame = True
                time.sleep(1.0 / 60)
            else:
                fid, raw = cam.read()
                if fid != last_fid and raw is not None:
                    gap = now - last_frame_t
                    if last_fid >= 0 and gap > CAMERA_PAUSE_SEC:
                        stall_gaps.append(gap)
                        if gap > 0.6 and not stalled:
                            notice, notice_until = f"相機剛剛卡了 {gap:.1f} 秒（手臂那段時間停住）", now + 2.0
                    last_fid, last_frame_t = fid, now
                    recorder.write(raw, now, fid)           # 錄的是原始畫面（還沒鏡像、沒有 HUD）
                    frame = cv2.flip(raw, 1) if mirror else raw.copy()
                    if frame.shape[0] < HUD_MIN_HEIGHT:
                        k = HUD_MIN_HEIGHT / frame.shape[0]
                        frame = cv2.resize(frame, (int(round(frame.shape[1] * k)), HUD_MIN_HEIGHT),
                                           interpolation=cv2.INTER_LINEAR)
                    t0 = time.perf_counter()
                    hands = tracker.process(frame)
                    infer_ms = 0.9 * infer_ms + 0.1 * (time.perf_counter() - t0) * 1000
                    new_frame = True

            if new_frame:
                if stalled:
                    print("[相機] 畫面恢復")
                    stalled = False
                h, w = frame.shape[:2]
                out = mapper.update(hands, w, h, now)
                if pad_ctl is not None:
                    pad_out, pad_keys = pad_ctl.update(pad_state, dt)
                    if use_pad:                     # 手把模式：指令全部來自手把（mapper 只給 HUD 用）
                        out = pad_out
                    else:                           # 手勢模式：手把只認「切換」鍵
                        pad_keys = [k for k in pad_keys if k in (TOGGLE_KEY, SURVEY_KEY)]
                    click_keys.extend(ord(k) for k in pad_keys)
                if calib is not None:
                    calib.update(mapper.right_hand, now, calib_in_zone(w, h))
                    if calib.done:
                        print(f"[校正] {calib.message}")
                        for line in calib.report:
                            print(line)
                        if calib.cal.source == "calibrated":
                            calibration.save()
                            print(f"[校正] 已存到 {CALIB_PATH}")
                        notice, notice_until = calib.message, now + 3.0
                        calib = None
                        if stage == "calib":
                            start_tutorial()
                if use_pad:
                    pass                            # 手把沒有離合：只在接上 / 拔掉時印訊息（PadReader）
                elif prev_clutch and not out.clutch:
                    r = mapper.right
                    if cfg.clutch_mode == "one_hand":
                        reason = "右手不在畫面"
                    else:
                        reason = "左手放開" if not (mapper.left.present and mapper.left.mode == LEFT_CLUTCH) else \
                            ("右手不在畫面" if not r.present else "右手位置跳動，重新定錨")
                    print(f"[離合] 放開：{reason}")
                elif out.clutch and not prev_clutch:
                    print(f"[離合] 握住 #{out.clutch_id}，手臂開始跟隨右手")
                prev_clutch = out.clutch
                if not use_pad and out.arm_rate and mapper.anchor is not None and mapper.hand_pos() is not None:
                    msg = stuck_diag.update(now, out.clutch, float(mapper.anchor[1] - mapper.hand_pos()[1]),
                                            cfg.rate_deadzone_m, float(out.arm_vel[1]), mapper.frozen,
                                            link.telem if link.connected else None)
                    if msg:
                        print(msg)
            elif now - last_frame_t > CAMERA_STALE_SEC and out.clutch:
                print(f"[相機] {now - last_frame_t:.1f} 秒沒有新畫面，放開離合")
                stalled = True
                mapper.reset_clutch()
                out.clutch = False
                prev_clutch = False

            for action in clicks:                           # HUD 按鈕
                if action[0] == "key":
                    click_keys.append(ord(action[1]))
                elif action[0] == "mode":
                    tuning.set_mode(action[1])
                elif action[0] == "param":
                    new = tuning.adjust(action[1], action[2], cfg, mapper, link.telem if link.connected else None)
                    if new is not None:
                        print(f"[參數] {action[1]} = {new if isinstance(new, str) else f'{new:g}'}")
                elif action[0] == "reset":
                    tuning.reset(cfg, MapperConfig(), mapper, link.telem if link.connected else None)
                    print("[參數] 全部恢復預設值")
                elif action[0] == "page":
                    tuning.set_page(action[1])
                elif action == ("dance", "start"):
                    link.fire(proto.EVENT_DANCE_START)
                elif action == ("dance", "write"):
                    link.fire(proto.EVENT_WRITE_START)
                elif action == ("dance", "stop"):
                    link.fire(proto.EVENT_DANCE_STOP)
                elif action == ("calib", "start") and calib is None and not use_pad:
                    toggle_calib()
                elif action == ("calib", "skip"):
                    if calib is not None:
                        toggle_calib()
                    elif stage == "calib":
                        print("[校正] 跳過，用原本的設定")
                        start_tutorial()
                elif action == ("tutorial", "skip") and tutorial.active:
                    end_tutorial("跳過")
                elif action == ("game", "start") and stage == "ready":
                    start_game()
                elif action == ("game", "next") and stage == "result":
                    next_player()
            clicks.clear()

            if new_frame or now - last_send_t >= SEND_PERIOD:
                link.send(out, paused or calib is not None or stage in ("calib", "ready", "result"),
                          tuning.isaac_params(), tutorial.view(), stage)
                last_send_t = now
            link.poll()

            telem = link.telem if link.connected else None
            game = (telem or {}).get("game") or {}
            space = (telem or {}).get("space")
            if space is not None:
                if isaac_space is not None and space > isaac_space:
                    click_keys.append(ord(" "))             # 在 Isaac 視窗按的空白鍵：當成在這裡按
                    print("[按鍵] Isaac 視窗按了空白鍵")
                isaac_space = space
            if survey_due is not None and now >= survey_due:
                survey_due = None
                if stage == "result" and survey.show():
                    print("[問卷] 遊戲結束，自動顯示 QR code")
            if stage == "play":
                if game.get("state") == "playing":
                    round_seen = True
                elif not round_seen and link.connected and now - round_t > 1.5:   # 開始的指令掉了：再送一次
                    round_t = now
                    link.fire(proto.EVENT_START_GAME)
                if round_seen and game.get("state") == "finished":
                    stage, result = "result", game.get("result")
                    survey_due = now + SURVEY_DELAY_SEC
                    mapper.reset_clutch()
                    r = result or {}
                    print(f"[遊戲] 結束（{'全部放進籃子' if r.get('reason') == 'all' else '時間到'}）："
                          f"{r.get('score', 0)} / {r.get('total', 0)}，用了 {r.get('time_used', 0):.1f} 秒")
            for cue in cues.update(telem):
                sound.play(cue)
                if use_pad and pad_reader is not None:
                    pad_reader.rumble(cue)          # 夾到禮物：手把震一下
            sound.music(stage != "result")         # 校正、教學、等開始、一局中都有背景音樂；結果畫面只放結束音效

            if new_frame:
                fps_n += 1
                left_cam = (out.cam_orbit, out.cam_zoom, mapper.left.present and mapper.left.mode == LEFT_CAMERA)
                if calib is None and tutorial.update(out.clutch, link.telem if link.connected else None, now,
                                                     out.too_far, left_cam):
                    link.fire(proto.EVENT_HOME)     # 「教學完成！」顯示的這幾秒手臂先回原位
                    mapper.home()
                    print("[教學] 完成")
            if stage == "tutorial" and not tutorial.active and tutorial.view() is None:
                end_tutorial("完成")                # 「教學完成！」顯示完才換「準備好了！」，不會一下就跳過去
            if now - fps_t >= 0.5:
                fps, fps_t, fps_n = fps_n / (now - fps_t), now, 0

            # 鏡頭卡住／還沒收到第一幀時，連線與暫停等資訊仍獨立刷新。
            if new_frame or (args.ui == "dashboard" and now - last_draw_t >= 0.1):
                last_draw_t = now
                game = (link.telem or {}).get("game") or {}
                score = game.get("score")
                if last_score is not None and score is not None and score > last_score:
                    flash, flash_until = f"+{score - last_score} 放進籃子！", now + 1.2
                last_score = score
                camera_stale = cam is not None and not use_pad and (last_fid < 0 or now - last_frame_t > CAMERA_STALE_SEC)
                info = {
                    "fps": 0.0 if camera_stale else fps, "paused": paused, "isaac_ok": link.connected,
                    "backend": "PS5 手把" if use_pad else backend_name + (f" {infer_ms:.0f} ms" if tracker is not None else ""),
                    "telem": link.telem if link.connected else None,
                    "flash": flash if now < flash_until else None,
                    "notice": notice if now < notice_until else None,
                    "busy": link.busy,
                    "camera_error": ((cam.last_error or ("相機畫面中斷，等待重新連線" if camera_stale else None))
                                     if cam is not None else None),
                    "camera_stale": camera_stale,
                    "calib": None if calib is None else calib.view(now),
                    "rec": recorder.elapsed(now) if recorder.active else None,
                    "tutorial": tutorial.view(),
                    "stage": stage,
                    "result": result,
                    "mode": tuning.mode,
                    "params": tuning.rows(cfg, link.telem if link.connected else None, default_cfg)
                    if tuning.mode == MODE_PRO else None,
                    "page": tuning.page, "pages": PAGES,
                    "dance": dance_view(link.telem if link.connected else None) if tuning.mode == MODE_PRO else None,
                    "dance_rows": tuning.rows(cfg, link.telem if link.connected else None, default_cfg, page="dance")
                    if tuning.mode == MODE_PRO else None,
                }
                shown = survey.draw(hud.draw(frame.copy(), mapper, out, info), hud.text)
                if shown.shape != shown_shape:              # 第一幀 / 切換模式：視窗照圖的比例調整
                    shown_shape = shown.shape               # （640x480 是 4:3，不要被拉成 16:9）
                    if not fullscreen:
                        if args.window_geometry is not None:
                            g = fit_aspect(args.window_geometry, shown.shape[1], shown.shape[0])
                            cv2.resizeWindow(WINDOW, g.width, g.height)
                            cv2.moveWindow(WINDOW, g.x, g.y)
                        else:
                            cv2.resizeWindow(WINDOW, int(args.height * shown.shape[1] / shown.shape[0]), args.height)
                screen = _fullscreen_size(args) if fullscreen else None
                if screen is not None:
                    shown, pad[0], pad[1] = letterbox(shown, *screen)
                else:
                    pad[0] = pad[1] = 0
                cv2.imshow(WINDOW, shown)
                if not display_configured:
                    # 先建立原生視窗並移到目標螢幕，再全螢幕，避免被放到主螢幕。
                    cv2.waitKey(1)
                    if args.window_geometry is not None:
                        g = fit_aspect(args.window_geometry, shown.shape[1], shown.shape[0])   # 保持畫面比例
                        cv2.resizeWindow(WINDOW, g.width, g.height)
                        cv2.moveWindow(WINDOW, g.x, g.y)
                        cv2.waitKey(1)
                    if fullscreen:
                        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                    display_configured = True

            key = cv2.waitKey(1 if new_frame else 3) & 0xFF
            if key == 255 and click_keys:
                key = click_keys.pop(0)
            if key in (ord("q"), 27):
                break
            if key == ord(" ") and stage == "ready":
                start_game()
            elif key == ord(" ") and stage == "tutorial" and not tutorial.active:
                end_tutorial("完成")                # 「教學完成！」時按空白鍵：不用等，直接到「準備好了！」
            elif key == ord(" ") and stage == "result":
                next_player()
            elif key == ord(" ") and stage == "calib":
                notice, notice_until = "請先校正手部（K）", now + 2.0
            elif key == ord(" "):
                paused = not paused
                print("[狀態] 暫停" if paused else "[狀態] 繼續")
            elif key == ord("h"):
                link.fire(proto.EVENT_HOME)
                mapper.home()
            elif key == ord("b"):
                mapper.recenter_hands()
                print("[狀態] 雙手回預設位置：右手放回右邊圓圈、左手放回左邊圓圈才重新生效")
            elif key == ord("r"):
                if stage == "play":
                    start_game()                    # 同一位玩家重玩這一局
                elif stage != "result":
                    link.fire(proto.EVENT_RESET_GAME)
            elif key == ord("c"):
                link.fire(proto.EVENT_RESET_CAMERA)
            elif key == ord("o"):
                mapper.open_gripper()
                if pad_ctl is not None:
                    pad_ctl.open_gripper()
                print("[夾爪] 張開")
            elif key == ord("j"):
                switch_control()
            elif key == ord(SURVEY_KEY):
                survey_due = None                   # 自己按過了：不要再自動跳出來
                shown_now = survey.toggle()
                if shown_now is None:
                    notice, notice_until = "讀不到問卷海報（路徑見終端機）", now + 3.0
                else:
                    print(f"[問卷] {'顯示' if shown_now else '關閉'} QR code")
            elif key == ord("g"):
                locked = mapper.toggle_grip_lock()
                print(f"[夾爪] {'鎖定（手指動作不影響夾爪）' if locked else '解鎖，跟著手指'}")
            elif key in (ord("-"), ord("="), ord("+")):
                gx, gz = mapper.scale_gain(0.8 if key == ord("-") else 1.25)
                tuning.sync_local(cfg)
                print(f"[敏感度] 手臂倍率 左右上下 ×{gx:.2f}、前後 ×{gz:.2f}")
                notice, notice_until = f"手臂倍率 ×{gx:.2f}", now + 1.5
            elif key == ord("v"):
                if cam is None:
                    print("[錄影] 滑鼠 / 手把模式沒有相機畫面可以錄")
                elif recorder.active:
                    recorder.stop()
                    notice, notice_until = "錄影已存檔（路徑見終端機）", now + 3.0
                else:
                    recorder.start(now)
            elif key in (ord("t"), ord("k")) and use_pad:
                print("[控制] 手把模式沒有手勢校正 / 教學（按 J 換回手勢）")
            elif key == ord("t"):
                if tutorial.active:
                    end_tutorial("跳過")
                elif stage != "calib":
                    start_tutorial()
            elif key == ord("p"):
                print(f"[狀態] {'專業' if tuning.toggle_mode() == MODE_PRO else '遊玩'}模式")
            elif key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
                shown_shape = None
            elif key == ord("k"):
                toggle_calib()
            elif key in (ord("["), ord("]")) and mouse is not None:
                mouse.zoom(1 if key == ord("]") else -1)
            elif key == ord("m") and cam is not None:
                mirror = not mirror
                print(f"[狀態] 鏡像 {'開' if mirror else '關'}")
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        # 離開前送幾個「放開離合」封包，讓手臂馬上停（夾爪維持原狀，不會把東西摔掉）
        recorder.stop()
        sound.close()
        if cam is not None:
            g = np.array(stall_gaps) if stall_gaps else np.zeros(0)
            used = time.monotonic() - session_t0
            print(f"[相機] 這次使用 {used:.0f} 秒：卡 >{CAMERA_PAUSE_SEC}s {len(g)} 次、>0.6s {int((g > 0.6).sum())} 次、"
                  f">{CAMERA_STALE_SEC}s（放開離合）{int((g > CAMERA_STALE_SEC).sum())} 次"
                  + (f"，最長 {g.max():.1f} 秒，卡住時間共 {g.sum() / max(used, 1e-6) * 100:.0f}%" if len(g) else "")
                  + ("　→ 常卡的話跑 python camera_check.py 找原因" if (g > 0.6).sum() >= 3 else ""))
        if link.gaps:
            print(f"[UDP] Isaac 遙測中斷 {len(link.gaps)} 次，最長 {max(link.gaps):.1f} 秒")
        mapper.reset_clutch()
        stop = ControlOutput(clutch=False, clutch_id=mapper.clutch_id)
        for _ in range(3):
            link.send(stop, paused=True)
        if cam is not None:
            cam.stop()
        if tracker is not None:
            tracker.close()
        if pad_reader is not None:
            pad_reader.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
