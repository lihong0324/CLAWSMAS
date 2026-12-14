# ============================================================
# 相機來源：DroidCam（或任何 OpenCV 讀得到的相機）
#
# 支援的 --source 寫法：
#   auto（預設）                   有接 USB 網路攝影機（例如 Logitech C922）就用它，沒有就用 DroidCam（DROIDCAM_DEFAULT）
#   usb / logi                     USB 網路攝影機（/dev/v4l/by-id/usb-*-video-index0，拔插後編號變了也找得到）
#   0 / 1 / 2 ...                  V4L2 裝置編號（DroidCam Linux 客戶端 + v4l2loopback 會開出 /dev/videoN）
#   /dev/video2                    直接給裝置路徑
#   192.168.1.23                   只給手機 IP：自動組成 DroidCam 的 MJPEG 網址 http://IP:4747/video
#   192.168.1.23:4747              IP + 埠
#   http://192.168.1.23:4747/video 完整網址（任何 MJPEG / RTSP 串流都可以）
#
# 背景執行緒一直讀最新的一幀、舊的丟掉：OpenCV 讀網路串流會在內部排隊，
# 主迴圈處理慢一點延遲就會越積越多（手勢遊戲最怕延遲），所以永遠只拿最新那張。
# 讀不到畫面超過 RECONNECT_SEC 秒就重開相機（USB 拔插後 /dev/videoN 可能換號，usb / auto 會重新找）。
# ============================================================

import os
import re
import sys
import threading
import time
import urllib.request
from collections import deque

# OpenCV 的 V4L2 讀一幀最多等這麼多秒（預設 10 秒：USB 相機卡住時整整 10 秒沒畫面才知道）。
# 要在第一次開 V4L2 相機之前設定；V4L2 不吃 CAP_PROP_READ_TIMEOUT_MSEC
os.environ.setdefault("OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT", "2")

import os as _os
# Windows：OpenCV 用 Media Foundation 開鏡頭預設要等約 9 秒，關掉硬體轉換剩不到 1 秒（要在 import cv2 之前設）
_os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
import cv2
import numpy as np

DROIDCAM_PORT = 4747
DROIDCAM_DEFAULT = "192.168.50.251:4747"   # 實驗室手機的 DroidCam（換手機 / IP 變了改這裡，或用 --source 覆寫）
DEFAULT_SOURCE = "auto"                    # 有 USB 網路攝影機就用它，沒有就用上面的 DroidCam
_V4L_BY_ID = "/dev/v4l/by-id"
_IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}(:\d+)?$")


def find_usb_webcam():
    """第一台 USB 網路攝影機的 /dev/videoN（每台會開兩個節點，index0 是畫面、index1 是 metadata）；沒有回傳 None"""
    try:
        names = sorted(os.listdir(_V4L_BY_ID))
    except OSError:
        return None
    for name in names:
        if name.startswith("usb-") and name.endswith("-video-index0"):
            return os.path.realpath(os.path.join(_V4L_BY_ID, name))
    return None


def resolve_source(src):
    """把 --source 字串轉成 cv2.VideoCapture 吃的參數"""
    s = str(src).strip()
    if s.lower() in ("auto", "usb", "logi", "webcam"):
        if sys.platform == "win32":
            return 0                                  # Windows：第一台攝影機（裝置編號 0），其他台用 --source 1 / 2 ...
        cam = find_usb_webcam()
        if cam is not None:
            return cam
        return resolve_source(DROIDCAM_DEFAULT) if s.lower() == "auto" else "（沒有找到 USB 網路攝影機）"
    if s.startswith("/dev/v4l/"):
        return os.path.realpath(s)                   # by-id / by-path 的連結 -> /dev/videoN（走 V4L2 + MJPG）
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
    """reader：opencv = cv2.VideoCapture（預設）；mjpeg = 自己讀 HTTP MJPEG、只解碼最新一張
    （只對 http 串流有效；OpenCV 底層的 FFmpeg 讀網路串流有時會囤積 / 卡住，這個讀法比較直接）"""

    RECONNECT_SEC = 1.0         # 連續這麼久讀不到畫面就重開相機

    def __init__(self, source, width=1280, height=720, fps=30, reader="opencv"):
        self.spec = source                        # 原本的 --source（usb / auto 重開時重新找裝置）
        self.source = resolve_source(source)
        self.reader = reader if str(self.source).startswith("http") else "opencv"
        self.width, self.height, self.fps = width, height, fps
        self._cap = None
        self._lock = threading.Lock()
        self._frame = None
        self._frame_id = 0
        self._running = False
        self._thread = None
        self.last_error = None
        self.arrivals = deque(maxlen=20000)       # 每一幀從相機讀到的時間（camera_check.py 診斷卡頓用）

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
        if self.reader == "mjpeg":
            return self._start_thread(self._loop_mjpeg, timeout)
        self._cap = self._open()
        if not self._cap.isOpened():
            reason = diagnose_stream(self.source) if str(self.source).startswith("http") else None
            raise RuntimeError(f"打不開相機來源: {self.source}\n" + (f"原因：{reason}\n" if reason else "") + _HELP)
        return self._start_thread(self._loop, timeout)

    def _start_thread(self, target, timeout):
        self._running = True
        self._thread = threading.Thread(target=target, daemon=True)
        self._thread.start()
        t0 = time.time()
        while self._frame is None and time.time() - t0 < timeout:
            time.sleep(0.02)
        if self._frame is None:
            self.stop()
            raise RuntimeError(f"相機 {self.source} 已開啟，但 {timeout:.0f} 秒內沒有收到畫面\n" + _HELP)
        h, w = self._frame.shape[:2]
        print(f"[相機] {self.source} 已連線，解析度 {w}x{h}（讀取方式 {self.reader}）")
        return self

    def start_retry(self):
        """start() 失敗時用：背景一直重試，相機接上就有畫面（不用重開程式）"""
        if self._running:
            return self
        self._running = True
        self._thread = threading.Thread(target=self._loop_mjpeg if self.reader == "mjpeg" else self._loop,
                                        daemon=True)
        self._thread.start()
        return self

    def _reopen(self):
        if self._cap is not None:
            self._cap.release()
        time.sleep(0.5)
        if str(self.spec).strip().lower() in ("auto", "usb", "logi", "webcam") \
                and str(self.source).startswith("/dev/video"):
            self.source = find_usb_webcam() or self.source    # 拔插後 /dev/videoN 可能換了
        self._cap = self._open()

    def _publish(self, frame):
        self.last_error = None
        self.arrivals.append(time.monotonic())
        with self._lock:
            self._frame = frame
            self._frame_id += 1

    def _loop_mjpeg(self):
        """HTTP MJPEG：找 JPEG 開頭 FFD8 / 結尾 FFD9；一次收到好幾張時只解碼最後一張（舊的直接丟，不累積延遲）"""
        while self._running:
            try:
                with urllib.request.urlopen(self.source, timeout=3.0) as r:
                    buf = b""
                    while self._running:
                        chunk = r.read1(65536)
                        if not chunk:
                            raise ConnectionError("串流中斷")
                        buf += chunk
                        latest = None
                        while True:
                            a = buf.find(b"\xff\xd8")
                            if a < 0:
                                buf = buf[-1:]
                                break
                            b = buf.find(b"\xff\xd9", a + 2)
                            if b < 0:
                                buf = buf[a:]
                                break
                            latest = buf[a:b + 2]
                            buf = buf[b + 2:]
                        if latest is not None:
                            frame = cv2.imdecode(np.frombuffer(latest, np.uint8), cv2.IMREAD_COLOR)
                            if frame is not None:
                                self._publish(frame)
            except Exception as e:
                if not self._running:
                    break
                self.last_error = f"相機串流中斷（{type(e).__name__}），重新連線中..."
                print(f"[相機] {self.last_error}")
                time.sleep(0.5)

    def _loop(self):
        fail_t0, tries = None, 0
        while self._running:
            cap = self._cap
            ok, frame = cap.read() if cap is not None and cap.isOpened() else (False, None)
            if not ok or frame is None:
                now = time.monotonic()
                fail_t0 = now if fail_t0 is None else fail_t0
                if now - fail_t0 >= self.RECONNECT_SEC:
                    # USB 拔插 / 網路斷線 / 手機螢幕關掉：重開相機（一直重試，接回去就恢復）
                    tries += 1
                    self.last_error = "相機讀取失敗，重新連線中..."
                    if tries == 1 or tries % 10 == 0:
                        print(f"[相機] {self.last_error}（第 {tries} 次，{self.source}）")
                    self._reopen()
                    fail_t0 = time.monotonic()
                time.sleep(0.02)
                continue
            if tries:
                print(f"[相機] 重新連線成功（{self.source}）")
            fail_t0, tries = None, 0
            self._publish(frame)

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



# ============================================================
# 錄影（手勢端按 V 開始 / 停止）：存相機原始畫面（還沒鏡像、沒有 HUD）+ 每幀時間戳記，
# 給 compare_backends.py 離線比較 MediaPipe / YOLO26 / 結合用。
#   recordings/rec_YYYYmmdd_HHMMSS.avi   MJPG（畫質好、寫入快）
#   recordings/rec_YYYYmmdd_HHMMSS.csv   frame, t（秒，從開始錄影算起）, cam_fid（相機幀編號：
#                                        跳號 = 電腦來不及處理、沒跳號但時間隔很久 = 相機沒送來）
# 寫檔在背景執行緒，不會拖慢手勢辨識；硬碟來不及寫時丟幀並在結束時回報。
# ============================================================
import csv
import os
import queue

RECORD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings")


class VideoRecorder:
    def __init__(self, fps=30.0, out_dir=RECORD_DIR):
        self.fps, self.out_dir = fps, out_dir
        self._q = None
        self._thread = None
        self.path = None
        self.t0 = None
        self.frames = 0
        self.dropped = 0

    @property
    def active(self):
        return self._thread is not None

    def elapsed(self, now):
        return 0.0 if self.t0 is None else now - self.t0

    def start(self, now):
        os.makedirs(self.out_dir, exist_ok=True)
        self.path = os.path.join(self.out_dir, time.strftime("rec_%Y%m%d_%H%M%S") + ".avi")
        self.t0, self.frames, self.dropped = now, 0, 0
        self._q = queue.Queue(maxsize=180)            # 約 6 秒的緩衝（硬碟偶爾卡一下不會丟幀）
        self._thread = threading.Thread(target=self._loop, args=(self._q, self.path), daemon=True)
        self._thread.start()
        print(f"[錄影] 開始：{self.path}")

    def write(self, frame, now, cam_fid=-1):
        if not self.active:
            return
        try:
            self._q.put_nowait((frame.copy(), now - self.t0, cam_fid))
            self.frames += 1
        except queue.Full:
            self.dropped += 1

    def stop(self):
        if not self.active:
            return None
        self._q.put(None)
        self._thread.join(timeout=10.0)
        self._thread = None
        secs = self.elapsed(time.monotonic())
        msg = f"[錄影] 結束：{self.frames} 幀（約 {secs:.0f} 秒）" + (f"，丟了 {self.dropped} 幀" if self.dropped else "")
        print(msg + f"\n        {self.path}\n        比較三種方法：python compare_backends.py {self.path}")
        path, self.t0 = self.path, None
        return path

    def _loop(self, q, path):
        writer = None
        with open(os.path.splitext(path)[0] + ".csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "t", "cam_fid"])
            idx = 0
            while True:
                item = q.get()
                if item is None:
                    break
                frame, t, fid = item
                if writer is None:
                    h, wd = frame.shape[:2]
                    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), self.fps, (wd, h))
                writer.write(frame)
                w.writerow([idx, f"{t:.4f}", fid])
                idx += 1
        if writer is not None:
            writer.release()


# ============================================================
# 直接讀 HTTP MJPEG 原始串流（不經過 OpenCV / FFmpeg），只數 JPEG 抵達的時間
# camera_check.py 用來分辨「手機 / 網路沒送來」還是「OpenCV 讀取方式的問題」
# ============================================================
class MjpegProbe:
    def __init__(self, url, timeout=5.0):
        self.url, self.timeout = url, timeout

    def run(self, seconds):
        """回傳 (每張 JPEG 完整收到的時間 list, 錯誤訊息或 None)"""
        times, buf = [], b""
        t_end = time.monotonic() + seconds
        try:
            with urllib.request.urlopen(self.url, timeout=self.timeout) as r:
                while time.monotonic() < t_end:
                    chunk = r.read1(65536) if hasattr(r, "read1") else r.read(4096)
                    if not chunk:
                        return times, "串流中斷（手機端關閉連線）"
                    buf += chunk
                    while True:
                        a = buf.find(b"\xff\xd8")
                        if a < 0:
                            buf = buf[-1:]
                            break
                        b = buf.find(b"\xff\xd9", a + 2)
                        if b < 0:
                            buf = buf[a:]
                            break
                        times.append(time.monotonic())
                        buf = buf[b + 2:]
        except Exception as e:
            return times, f"{type(e).__name__}: {e}"
        return times, None
