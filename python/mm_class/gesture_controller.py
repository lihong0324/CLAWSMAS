# ============================================================
# mm_class 手勢遙控 —— 相機 / 手勢端主程式（一般 Python 環境執行，不是貼進 Isaac Sim）
#
#   DroidCam 畫面 -> MediaPipe 手部關鍵點 -> 右手 = 手臂、左手 = 視角 -> UDP 指令 -> Isaac Sim
#                                                           <- UDP 遙測（末端位置、分數）
#   同時在相機畫面上畫出遊戲操控 HUD。
#
# 執行（先 conda activate mm_game，環境建立方式見 README.md）：
#   python gesture_controller.py                              # 預設 DroidCam 192.168.50.251:4747
#   python gesture_controller.py --source 192.168.1.23        # 其他手機 IP
#   python gesture_controller.py --source /dev/video2         # DroidCam 虛擬攝影機
#   python gesture_controller.py --source mouse               # 沒有相機：滑鼠模擬手（測 Isaac 端用）
#
# 視窗按鍵：空白鍵 暫停/繼續   H 手臂回原位   C 重設視角   R 重新開始遊戲   M 切換鏡像   Q / Esc 離開
# 手勢：右手 握拳 = 前後左右、只伸食指 = 升降；左手 握拳 = 左右環繞 / 上下放大縮小；
#       張開手 = 放開（不動）；雙手張開舉高 1.5 秒 = 手臂回原位
#       「前」= 遠離鏡頭、「右」= 畫面右邊，視角轉了方向也跟著轉
# ============================================================

import argparse
import random
import socket
import time

import os as _os
# Windows：OpenCV 用 Media Foundation 開鏡頭預設要等約 9 秒，關掉硬體轉換剩不到 1 秒（要在 import cv2 之前設）
_os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
import cv2
import numpy as np

import mm_protocol as proto
from camera_source import DEFAULT_SOURCE
from gesture_logic import POSE_FIST, POSE_OPEN, POSE_POINT, ControlOutput, GestureMapper, MapperConfig, synthetic_hand

WINDOW = "MM Gesture Control"
SEND_PERIOD = 1.0 / proto.CMD_RATE_HZ
# 相機超過這麼久沒有新畫面才放開搖桿。DroidCam 走 Wi-Fi 偶爾會卡個幾百毫秒，
# 這段期間沿用上一筆指令繼續送（心跳），不要讓 Isaac 端的 watchdog 以為斷線而停住手臂
CAMERA_STALE_SEC = 0.6


def parse_args():
    ap = argparse.ArgumentParser(description="手勢控制 Isaac Sim FR3 手臂")
    ap.add_argument("--source", default=DEFAULT_SOURCE,
                    help=f"相機：手機 IP[:埠] / 裝置編號 / /dev/videoN / 串流網址 / mouse（滑鼠模擬），預設 {DEFAULT_SOURCE}")
    ap.add_argument("--host", default=proto.CMD_HOST, help="Isaac Sim 所在電腦的 IP")
    ap.add_argument("--port", type=int, default=proto.CMD_PORT)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--no-mirror", action="store_true", help="不要左右鏡像（相機在使用者背後時才用）")
    ap.add_argument("--assign", choices=("side", "label"), default="side",
                    help="side：畫面右半邊的手當右手（預設，最穩）；label：用 mediapipe 左右手判斷")
    ap.add_argument("--stick-mode", choices=("fixed", "anchor"), default="fixed",
                    help="fixed：兩個圓固定在畫面上；anchor：握下去那一刻的手掌位置就是圓心")
    ap.add_argument("--deadzone", type=float, default=None, help="覆寫兩個圓的死區 (0~0.9)")
    ap.add_argument("--font", default=None, help="中文字型路徑（預設自動找 Noto Sans CJK）")
    return ap.parse_args()


def build_config(args):
    cfg = MapperConfig(assign=args.assign)
    for stick in (cfg.arm, cfg.camera):
        stick.mode = args.stick_mode
        if args.deadzone is not None:
            stick.deadzone = float(np.clip(args.deadzone, 0.0, 0.9))
    return cfg


def describe_stop(st):
    """從「握著」變成放開時，說明原因（印在終端機，方便排查「動到一半停住」）"""
    if not st.present:
        return "偵測不到手（手出畫面 / 太快模糊 / 光線不足）"
    return f"手形被判斷成「{st.pose}」（張開手 = 放開）"


class MouseHands:
    """--source mouse：沒有相機時用滑鼠模擬一隻手。滑鼠在畫面右半 = 右手（手臂）、左半 = 左手（視角）；
    按住左鍵 = 握拳、按住右鍵 = 只伸食指（升降）、不按 = 張開手；滑鼠移出視窗 = 手離開畫面"""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.pos = None
        self.pose = POSE_OPEN
        cv2.setMouseCallback(WINDOW, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            self.pos = (x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            self.pose = POSE_FIST
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.pose = POSE_POINT
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            self.pose = POSE_OPEN

    def frame(self):
        img = np.full((self.h, self.w, 3), 40, np.uint8)
        cv2.putText(img, "MOUSE TEST MODE", (self.w // 2 - 170, self.h - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (90, 90, 90), 2, cv2.LINE_AA)
        return img

    def hands(self):
        if self.pos is None or not (0 < self.pos[0] < self.w - 1 and 0 < self.pos[1] < self.h - 1):
            return []
        return [synthetic_hand(self.pos, scale=self.h * 0.08, pose=self.pose)]


class IsaacLink:
    """UDP：送指令、收遙測（同一個 socket，非阻塞）"""

    def __init__(self, host, port):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.seq = 0
        self.sid = random.randrange(1, 2 ** 31)
        self.telem = None
        self.telem_t = -1e9
        self._event = None
        self._event_id = 0
        self._event_t = -1e9

    def fire(self, event):
        self._event_id += 1
        self._event, self._event_t = event, time.monotonic()
        print(f"[指令] {event}")

    def send(self, out, paused):
        now = time.monotonic()
        event = self._event if now - self._event_t < proto.EVENT_REPEAT_SEC else None
        if paused:
            jx = jy = jz = orbit = zoom = 0.0
            active = False
        else:
            jx, jy, jz, active = out.jx, out.jy, out.jz, out.active
            orbit, zoom = out.cam_orbit, out.cam_zoom
        self.seq += 1
        msg = proto.make_cmd(self.seq, jx, jy, jz, active, paused, event, self._event_id, self.sid,
                             cam_orbit=orbit, cam_zoom=zoom)
        try:
            self.sock.sendto(proto.encode(msg), self.addr)
        except OSError:
            pass                                   # Isaac 還沒開時 Linux 可能回 ECONNREFUSED，忽略

    def poll(self):
        while True:
            try:
                data, _ = self.sock.recvfrom(65535)
            except (BlockingIOError, ConnectionRefusedError, OSError):
                break
            msg = proto.decode(data)
            if msg and msg.get("type") == "telem":
                self.telem, self.telem_t = msg, time.monotonic()

    @property
    def connected(self):
        return time.monotonic() - self.telem_t < 1.0


def main():
    args = parse_args()
    cfg = build_config(args)
    mirror = not args.no_mirror

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, args.width, args.height)

    # 相機 / 手部追蹤（mouse 模式不需要，也就不用裝 mediapipe 就能測 Isaac 端）
    mouse = cam = tracker = None
    if args.source == "mouse":
        mouse = MouseHands(args.width, args.height)
    else:
        from camera_source import CameraSource
        from hand_tracker import HandTracker
        cam = CameraSource(args.source, args.width, args.height).start()
        tracker = HandTracker(num_hands=2)

    from hud import Hud
    hud = Hud(cfg, font_path=args.font)
    mapper = GestureMapper(cfg)
    link = IsaacLink(args.host, args.port)
    print(f"[UDP] 指令送往 {args.host}:{args.port}")

    paused = False
    last_fid = -1
    last_frame_t = time.monotonic()
    last_send_t = 0.0
    out = ControlOutput()
    prev_engaged = {"right": False, "left": False}
    fps, fps_t, fps_n = 0.0, time.monotonic(), 0
    last_score = None
    flash, flash_until = None, 0.0
    frame = None
    stalled = False

    try:
        while True:
            now = time.monotonic()
            new_frame = False
            if mouse is not None:
                frame = mouse.frame()
                hands = mouse.hands()
                new_frame = True
                time.sleep(1.0 / 60)
            else:
                fid, raw = cam.read()
                if fid != last_fid:
                    last_fid, last_frame_t = fid, now
                    frame = cv2.flip(raw, 1) if mirror else raw.copy()
                    hands = tracker.process(frame)
                    new_frame = True

            if new_frame:
                if stalled:
                    print("[相機] 畫面恢復")
                    stalled = False
                h, w = frame.shape[:2]
                out = mapper.update(hands, w, h, now)
                if out.event == "home" and not paused:
                    link.fire(proto.EVENT_HOME)
                for side, name in (("right", "右手 · 手臂"), ("left", "左手 · 視角")):
                    st = getattr(mapper, side)
                    if prev_engaged[side] and not st.engaged:
                        print(f"[{name}] 放開：{describe_stop(st)}")
                    prev_engaged[side] = st.engaged
            elif now - last_frame_t > CAMERA_STALE_SEC and (out.active or out.cam_active):
                print(f"[相機] {now - last_frame_t:.1f} 秒沒有新畫面，放開搖桿")
                stalled = True
                out = mapper.update([], args.width, args.height, now + 10)   # +10：跳過寬限期，立刻放開
                prev_engaged = {"right": False, "left": False}               # 原因已經印過，不要再印一次

            # 心跳：固定頻率送指令（有新畫面就立刻送），相機短暫卡住時手臂不會被 watchdog 停掉
            if new_frame or now - last_send_t >= SEND_PERIOD:
                link.send(out, paused)
                last_send_t = now
            link.poll()

            if new_frame:
                game = (link.telem or {}).get("game") or {}
                score = game.get("score")
                if last_score is not None and score is not None and score > last_score:
                    flash, flash_until = f"+{score - last_score} 金幣！", now + 1.0
                last_score = score

                fps_n += 1
                if now - fps_t >= 0.5:
                    fps, fps_t, fps_n = fps_n / (now - fps_t), now, 0

                info = {
                    "fps": fps, "paused": paused, "isaac_ok": link.connected,
                    "telem": link.telem if link.connected else None,
                    "flash": flash if now < flash_until else None,
                    "camera_error": cam.last_error if cam is not None else None,
                }
                hud.draw(frame, mapper, out, info)
                cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1 if new_frame else 3) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
                print("[狀態] 暫停" if paused else "[狀態] 繼續")
            elif key == ord("h"):
                link.fire(proto.EVENT_HOME)
            elif key == ord("r"):
                link.fire(proto.EVENT_RESET_GAME)
            elif key == ord("c"):
                link.fire(proto.EVENT_RESET_CAMERA)
            elif key == ord("m") and mouse is None:
                mirror = not mirror
                print(f"[狀態] 鏡像 {'開' if mirror else '關'}")
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        # 離開前送幾個「放開」封包，讓手臂馬上停（不必等 Isaac 端的 watchdog）
        for _ in range(3):
            link.send(mapper.update([], 1, 1, time.monotonic() + 10), paused=True)
        if cam is not None:
            cam.stop()
        if tracker is not None:
            tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
