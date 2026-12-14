# ============================================================
# 相機來源：DroidCam（或任何 OpenCV 讀得到的相機）
#
# 支援的 --source 寫法：
#   0 / 1 / 2 ...                  V4L2 裝置編號（DroidCam Linux 客戶端 + v4l2loopback 會開出 /dev/videoN）
#   /dev/video2                    直接給裝置路徑
#   192.168.1.23                   只給手機 IP：自動組成 DroidCam 的 MJPEG 網址 http://IP:4747/video
#   192.168.1.23:4747              IP + 埠
#   http://192.168.1.23:4747/video 完整網址（任何 MJPEG / RTSP 串流都可以）
#
# 背景執行緒一直讀最新的一幀、舊的丟掉：OpenCV 讀網路串流會在內部排隊，
# 主迴圈處理慢一點延遲就會越積越多（手勢遊戲最怕延遲），所以永遠只拿最新那張。
# ============================================================

import re
import sys
import threading
import time
import urllib.request

import os as _os
# Windows：OpenCV 用 Media Foundation 開鏡頭預設要等約 9 秒，關掉硬體轉換剩不到 1 秒（要在 import cv2 之前設）
_os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
import cv2

DROIDCAM_PORT = 4747
DEFAULT_SOURCE = "192.168.50.251:4747"   # 實驗室手機的 DroidCam（換手機 / IP 變了改這裡，或用 --source 覆寫）
_IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}(:\d+)?$")


def resolve_source(src):
    """把 --source 字串轉成 cv2.VideoCapture 吃的參數"""
    s = str(src).strip()
    if s.isdigit():
        return int(s)
    if _IP_RE.match(s):
        host = s if ":" in s else f"{s}:{DROIDCAM_PORT}"
        return f"http://{host}/video"
    return s


def diagnose_stream(url, timeout=3.0):
    """網路串流打不開時，直接用 HTTP 看一下手機回了什麼，回傳一句中文原因"""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            ctype = r.headers.get("Content-Type", "")
            head = r.read(2048).decode("utf-8", "ignore")
    except Exception as e:
        return f"連不到 {url}（{e}）：確認手機 DroidCam 有開、跟電腦在同一個網路、IP 沒變"
    if "droidcam_busy" in head or "DroidCam is Busy" in head:
        return ("DroidCam 正被其他程式使用（同時只能一個客戶端）：關掉電腦上的 droidcam 視窗 / "
                "瀏覽器分頁（pkill droidcam），或在手機 App 上重新開始")
    if "multipart" not in ctype and "image" not in ctype:
        return f"{url} 回傳的不是影像串流（Content-Type: {ctype}），網址可能不對"
    return None


class CameraSource:
    def __init__(self, source, width=1280, height=720, fps=30):
        self.source = resolve_source(source)
        self.width, self.height, self.fps = width, height, fps
        self._cap = None
        self._lock = threading.Lock()
        self._frame = None
        self._frame_id = 0
        self._running = False
        self._thread = None
        self.last_error = None

    def _open(self):
        if isinstance(self.source, int) or str(self.source).startswith("/dev/video"):
            # Windows 沒有 V4L2：用 Media Foundation（DirectShow 在筆電鏡頭 720p 只有 10 fps，MSMF 有 30 fps）
            backend = cv2.CAP_MSMF if sys.platform == "win32" else cv2.CAP_V4L2
            cap = cv2.VideoCapture(self.source, backend)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
        else:
            cap = cv2.VideoCapture(self.source)   # 網路串流的解析度由手機端 DroidCam 設定決定
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def start(self, timeout=8.0):
        self._cap = self._open()
        if not self._cap.isOpened():
            reason = diagnose_stream(self.source) if str(self.source).startswith("http") else None
            raise RuntimeError(f"打不開相機來源: {self.source}\n" + (f"原因：{reason}\n" if reason else "") + _HELP)
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        t0 = time.time()
        while self._frame is None and time.time() - t0 < timeout:
            time.sleep(0.02)
        if self._frame is None:
            self.stop()
            raise RuntimeError(f"相機 {self.source} 已開啟，但 {timeout:.0f} 秒內沒有收到畫面\n" + _HELP)
        h, w = self._frame.shape[:2]
        print(f"[相機] {self.source} 已連線，解析度 {w}x{h}")
        return self

    def _loop(self):
        fails = 0
        while self._running:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                fails += 1
                if fails % 30 == 0:
                    # 網路斷線 / 手機螢幕關掉：重開一次串流
                    self.last_error = "相機讀取失敗，重新連線中..."
                    print(f"[相機] {self.last_error}")
                    self._cap.release()
                    time.sleep(0.5)
                    self._cap = self._open()
                time.sleep(0.01)
                continue
            fails = 0
            self.last_error = None
            with self._lock:
                self._frame = frame
                self._frame_id += 1

    def read(self):
        """回傳 (frame_id, frame)；frame_id 沒變代表還沒有新畫面"""
        with self._lock:
            return self._frame_id, self._frame

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()


_HELP = """排查方式：
  1. DroidCam 網路模式：手機開 DroidCam App，電腦跟手機同一個 Wi-Fi，
     用 --source <手機畫面上的 Wi-Fi IP>（直接讀 MJPEG，不需要裝 Linux 客戶端）。
     注意 DroidCam 同一時間只能給一個客戶端：先關掉電腦上的 droidcam 視窗。
  2. DroidCam 虛擬攝影機模式：先開 droidcam 客戶端連上手機，
     再用 `ls /dev/video*` 看裝置編號，--source /dev/videoN。
     沒有 /dev/video* 代表 v4l2loopback-dc 模組沒載入：sudo modprobe v4l2loopback-dc
  3. 用 --source 0 測電腦內建 webcam，確認是 DroidCam 端還是程式端的問題。"""
