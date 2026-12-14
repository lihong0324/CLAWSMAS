# ============================================================
# CLAWSMAS 測試面板（Windows，單一螢幕測試用）
#
#   python\mm_gripper\run_test_ui.bat
#   或  <mm_game 的 python> python\mm_gripper\test_launcher.py
#
# 一個視窗裡就能：檢查環境、預覽筆電鏡頭、開單螢幕遊玩、在同一個螢幕左右分割模擬雙螢幕、
# 只開 Isaac / 只開手勢端、跑離線測試、一鍵全部停止。子程式的輸出顯示在下方紀錄區，
# Isaac 的完整紀錄另外存在 %TEMP%\clawsmas_logs\。
# ============================================================

import argparse
import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))           # python/mm_gripper/
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
ISAAC_SIM_DIR = os.environ.get("ISAAC_SIM_DIR", r"C:\isaac-sim-5.1")
MM_PYTHON = os.environ.get("MM_PYTHON") or sys.executable
LOG_DIR = os.path.join(os.environ.get("TEMP", HERE), "clawsmas_logs")
# 鏡頭預覽 / 環境檢查會在這個程式裡開鏡頭：Media Foundation 不關硬體轉換要等約 9 秒（要在 import cv2 之前）
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

CAMERA_CHOICES = ("0  筆電鏡頭", "1  第二台鏡頭", "mouse  滑鼠模擬（不用鏡頭）", "gamepad  PS5 手把（不用鏡頭）")
# Isaac 的輸出很多，紀錄區只顯示這些（完整的在 LOG_DIR）
ISAAC_KEYWORDS = ("[MY]", "[RESULT]", "[CHECK]", "Traceback", "Error", "error:", "Exception", "[字型]")
# MediaPipe / TFLite 的底層訊息、Isaac 的 [Warning]：不影響遊戲，只留在完整紀錄裡
NOISE_PREFIXES = ("INFO:", "W0000", "I0000", "E0000", "WARNING: Logging before", "=== Source Location",
                  "./third_party/")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
KEYS_HELP = ("鏡頭視窗：Q 離開、F 全螢幕、K 手部校正　｜　"
             "Isaac 視窗：F11 全螢幕、F7 顯示 / 隱藏介面")


def dpi_aware():
    if sys.platform != "win32":
        return
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        ctypes.windll.user32.SetProcessDPIAware()


def work_area():
    """主螢幕扣掉工作列的區域（實際像素）：(x, y, w, h)"""
    if sys.platform != "win32":
        return 0, 0, 1920, 1080
    import ctypes
    from ctypes import wintypes
    r = wintypes.RECT()
    ctypes.windll.user32.SystemParametersInfoW(0x30, 0, ctypes.byref(r), 0)   # SPI_GETWORKAREA
    return r.left, r.top, r.right - r.left, r.bottom - r.top


def split_geometry(isaac_ratio, title_bar=64, aspect=(16, 9)):
    """同一個螢幕左右分割：左 = Isaac，右 = 鏡頭 + 操作資訊。回傳兩個 WIDTHxHEIGHT+X+Y。
    兩邊都是 1920x1080 的畫面：每塊都縮成 16:9（不拉伸），上下置中"""
    from display_layout import WindowGeometry, fit_aspect
    x, y, w, h = work_area()
    left = int(w * isaac_ratio)
    height = h - title_bar                       # 視窗標題列在外面，扣掉才不會超出工作列
    sim = fit_aspect(WindowGeometry(left, height, x, y), *aspect)
    cam = fit_aspect(WindowGeometry(w - left, height, x + left, y), *aspect)
    return sim.spec, cam.spec


def kill_tree(proc):
    if proc is None or proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                       capture_output=True, creationflags=NO_WINDOW)
    else:
        proc.kill()


# ---------------- 鏡頭預覽（子程式：test_launcher.py --preview SOURCE） ----------------
def run_preview(source):
    import cv2
    dpi_aware()
    from camera_source import CameraSource
    cam = CameraSource(source)
    cam.start()
    win = "鏡頭預覽（Q / Esc 關閉）"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 540)
    last_id, frames, t0, fps = None, 0, time.time(), 0.0
    try:
        while True:
            fid, frame = cam.read()
            if frame is not None and fid != last_id:
                last_id = fid
                frames += 1
                if time.time() - t0 >= 1.0:
                    fps, frames, t0 = frames / (time.time() - t0), 0, time.time()
                shown = cv2.flip(frame, 1)
                cv2.putText(shown, f"{shown.shape[1]}x{shown.shape[0]}  {fps:.1f} fps", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                cv2.imshow(win, shown)
            key = cv2.waitKey(10) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cam.stop()
        cv2.destroyAllWindows()


# ---------------- 面板 ----------------
class Launcher:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.root = tk, root
        self.procs = {}                          # name -> Popen
        self.lines = queue.Queue()
        os.makedirs(LOG_DIR, exist_ok=True)

        root.title("CLAWSMAS 測試面板")
        font = ("Microsoft JhengHei UI", 11)
        style = ttk.Style()
        style.configure(".", font=font)
        style.configure("Big.TButton", font=("Microsoft JhengHei UI", 12, "bold"), padding=8)
        style.configure("TButton", padding=6)

        pad = {"padx": 8, "pady": 4}
        frm = ttk.Frame(root, padding=12)
        frm.pack(fill="both", expand=True)

        # 設定
        cfg = ttk.LabelFrame(frm, text="設定", padding=8)
        cfg.pack(fill="x")
        self.camera = tk.StringVar(value=CAMERA_CHOICES[0])
        self.backend = tk.StringVar(value="mediapipe")
        self.mode = tk.StringVar(value="play")
        self.theme = tk.StringVar(value="christmas")
        self.ratio = tk.IntVar(value=50)
        self.minimize = tk.BooleanVar(value=True)
        self.eco = tk.BooleanVar(value=os.environ.get("MM_ECO", "").strip().lower() in ("1", "true", "yes", "on"))
        rows = (("鏡頭", ttk.Combobox(cfg, textvariable=self.camera, values=CAMERA_CHOICES, width=28, state="readonly")),
                ("手部追蹤", ttk.Combobox(cfg, textvariable=self.backend, values=("mediapipe", "yolo", "fusion"),
                                       width=12, state="readonly")),
                ("操作模式", ttk.Combobox(cfg, textvariable=self.mode, values=("play", "pro"), width=12, state="readonly")),
                ("場景", ttk.Combobox(cfg, textvariable=self.theme, values=("christmas", "classic"),
                                    width=12, state="readonly")))
        for i, (label, widget) in enumerate(rows):
            ttk.Label(cfg, text=label).grid(row=i // 2, column=(i % 2) * 2, sticky="w", **pad)
            widget.grid(row=i // 2, column=(i % 2) * 2 + 1, sticky="w", **pad)
        ttk.Label(cfg, text="分割時 Isaac 佔寬度").grid(row=2, column=0, sticky="w", **pad)
        ratio_row = ttk.Frame(cfg)
        ratio_row.grid(row=2, column=1, columnspan=3, sticky="w", **pad)
        ttk.Scale(ratio_row, from_=35, to=65, variable=self.ratio, length=180,
                  command=lambda v: self.ratio.set(int(float(v)))).pack(side="left")
        ttk.Label(ratio_row, textvariable=self.ratio, width=3).pack(side="left", padx=4)
        ttk.Label(ratio_row, text="%").pack(side="left")
        ttk.Checkbutton(cfg, text="開遊戲後自動縮小這個面板", variable=self.minimize).grid(
            row=3, column=0, columnspan=4, sticky="w", **pad)
        ttk.Checkbutton(cfg, text="Isaac 省電模式（筆電太燙時：每秒 20 張、半解析度、關反射等特效）",
                        variable=self.eco).grid(row=4, column=0, columnspan=4, sticky="w", **pad)

        # 主要按鈕
        main = ttk.LabelFrame(frm, text="遊玩測試", padding=8)
        main.pack(fill="x", pady=(10, 0))
        ttk.Button(main, text="▶ 單螢幕遊玩", style="Big.TButton", command=self.play_single).grid(
            row=0, column=0, sticky="ew", **pad)
        ttk.Button(main, text="▶ 模擬雙螢幕（左右分割）", style="Big.TButton", command=self.play_split).grid(
            row=0, column=1, sticky="ew", **pad)
        ttk.Button(main, text="■ 全部停止", style="Big.TButton", command=self.stop_all).grid(
            row=0, column=2, sticky="ew", **pad)
        for c in range(3):
            main.columnconfigure(c, weight=1)

        tools = ttk.LabelFrame(frm, text="單項檢查", padding=8)
        tools.pack(fill="x", pady=(10, 0))
        buttons = (("環境檢查", self.check_env), ("鏡頭預覽", self.preview),
                   ("只開 Isaac", lambda: self.start_isaac(split=False)),
                   ("只開手勢端", lambda: self.start_gesture(split=False)),
                   ("離線測試 (pytest)", self.run_pytest), ("開紀錄資料夾", lambda: os.startfile(LOG_DIR)))
        for i, (text, cmd) in enumerate(buttons):
            ttk.Button(tools, text=text, command=cmd).grid(row=i // 3, column=i % 3, sticky="ew", **pad)
        for c in range(3):
            tools.columnconfigure(c, weight=1)

        # 狀態 + 紀錄
        status = ttk.Frame(frm)
        status.pack(fill="x", pady=(10, 4))
        self.status_vars = {}
        for name in ("Isaac", "手勢端", "預覽", "測試"):
            var = tk.StringVar(value=f"{name}：—")
            self.status_vars[name] = var
            ttk.Label(status, textvariable=var, width=14).pack(side="left")
        ttk.Label(frm, text=KEYS_HELP, foreground="#666").pack(fill="x")

        log_frame = ttk.Frame(frm)
        log_frame.pack(fill="both", expand=True, pady=(6, 0))
        self.log = tk.Text(log_frame, height=16, wrap="word", font=("Consolas", 10),
                           background="#1e1e1e", foreground="#d4d4d4", insertbackground="#d4d4d4")
        scroll = ttk.Scrollbar(log_frame, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.log.tag_configure("err", foreground="#f48771")
        self.log.tag_configure("ok", foreground="#89d185")
        self.log.tag_configure("me", foreground="#4fc1ff")

        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.say(f"Isaac Sim：{ISAAC_SIM_DIR}\n手勢端 python：{MM_PYTHON}\n完整紀錄：{LOG_DIR}", "me")
        self.root.after(100, self.pump)

    # ---------- 紀錄 ----------
    def say(self, text, tag=None):
        self.lines.put((text, tag))

    def pump(self):
        try:
            while True:
                text, tag = self.lines.get_nowait()
                if tag is None:
                    low = text.lower()
                    if "traceback" in low or "error" in low or "失敗" in text or "找不到" in text:
                        tag = "err"
                    elif "pass" in low or "就緒" in text or "已連線" in text or "passed" in low:
                        tag = "ok"
                self.log.insert("end", text.rstrip("\n") + "\n", tag)
                self.log.see("end")
        except queue.Empty:
            pass
        for name, var in self.status_vars.items():
            p = self.procs.get(name)
            state = "—" if p is None else ("執行中" if p.poll() is None else f"結束({p.returncode})")
            var.set(f"{name}：{state}")
        self.root.after(150, self.pump)

    # ---------- 子程式 ----------
    def _env(self, isaac=False):
        env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        env["MM_SCENE_THEME"] = self.theme.get()
        if isaac:              # Isaac 的 python 不能帶著 conda 環境的變數跑
            for k in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_SHLVL", "PYTHONPATH", "PYTHONHOME"):
                env.pop(k, None)
        return env

    def _spawn(self, name, cmd, cwd, env, keywords=None):
        old = self.procs.get(name)
        if old is not None and old.poll() is None:
            self.say(f"[面板] {name} 已經在執行，先按「全部停止」", "err")
            return None
        self.say(f"[面板] 啟動 {name}：{' '.join(cmd)}", "me")
        log_path = os.path.join(LOG_DIR, f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log")
        try:
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
        except OSError as e:
            self.say(f"[面板] {name} 啟動失敗：{e}", "err")
            return None
        self.procs[name] = proc

        def reader():
            with open(log_path, "w", encoding="utf-8") as f:
                for raw in proc.stdout:
                    line = raw.decode("utf-8", "replace")
                    f.write(line)
                    if line.startswith(NOISE_PREFIXES) or "[Warning]" in line:
                        continue
                    if keywords is None or any(k in line for k in keywords):
                        self.say(f"[{name}] {line}")
            self.say(f"[面板] {name} 結束（代碼 {proc.wait()}），紀錄：{log_path}", "me")

        threading.Thread(target=reader, daemon=True).start()
        return proc

    def camera_source(self):
        return self.camera.get().split()[0]

    def start_isaac(self, split, geometry=None):
        python_bat = os.path.join(ISAAC_SIM_DIR, "python.bat")
        if not os.path.isfile(python_bat):
            self.say(f"[面板] 找不到 Isaac Sim：{python_bat}（設定環境變數 ISAAC_SIM_DIR）", "err")
            return None
        cmd = ["cmd", "/c", python_bat, os.path.join(HERE, "launch_mm_gripper.py"), "--scene-theme", self.theme.get()]
        if split:
            cmd += ["--dashboard", "--window-geometry", geometry]
        if self.eco.get():
            cmd.append("--eco")
        return self._spawn("Isaac", cmd, ROOT, self._env(isaac=True), ISAAC_KEYWORDS)

    def start_gesture(self, split, geometry=None):
        cmd = [MM_PYTHON, "-u", os.path.join(HERE, "gesture_controller.py"), "--source", self.camera_source(),
               "--backend", self.backend.get(), "--mode", self.mode.get()]
        if split:
            cmd += ["--ui", "dashboard", "--window-geometry", geometry]
        return self._spawn("手勢端", cmd, HERE, self._env())

    def play_single(self):
        if self.start_isaac(split=False) and self.start_gesture(split=False):
            self.say("[面板] Isaac 載入約 1～2 分鐘，手勢端會等 Isaac 回應後才控制手臂", "me")
            self._maybe_minimize()

    def play_split(self):
        sim, cam = split_geometry(self.ratio.get() / 100)
        self.say(f"[面板] 左右分割：Isaac {sim}　鏡頭 {cam}", "me")
        if self.start_isaac(split=True, geometry=sim) and self.start_gesture(split=True, geometry=cam):
            self.say("[面板] Isaac 載入約 1～2 分鐘", "me")
            self._maybe_minimize()

    def _maybe_minimize(self):
        if self.minimize.get():
            self.root.after(1500, self.root.iconify)

    def preview(self):
        if self.camera_source() == "mouse":
            self.say("[面板] 滑鼠模擬沒有鏡頭可以預覽", "err")
            return
        if self.procs.get("手勢端") is not None and self.procs["手勢端"].poll() is None:
            self.say("[面板] 手勢端正在用鏡頭，先停止再預覽", "err")
            return
        self._spawn("預覽", [MM_PYTHON, "-u", os.path.abspath(__file__), "--preview", self.camera_source()],
                    HERE, self._env())

    def run_pytest(self):
        self._spawn("測試", [MM_PYTHON, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"], ROOT, self._env())

    def check_env(self):
        ratio = self.ratio.get() / 100                 # tkinter 變數只能在主執行緒讀
        src = self.camera_source()
        busy = self.procs.get("手勢端") is not None and self.procs["手勢端"].poll() is None

        def work():
            ok = lambda b: "OK " if b else "缺少"
            self.say("[檢查] ---- 環境檢查 ----", "me")
            self.say(f"[檢查] {ok(os.path.isfile(MM_PYTHON))} 手勢端 python：{MM_PYTHON}")
            isaac_ok = os.path.isfile(os.path.join(ISAAC_SIM_DIR, "python.bat"))
            self.say(f"[檢查] {ok(isaac_ok)} Isaac Sim：{ISAAC_SIM_DIR}", None if isaac_ok else "err")
            for f in ("mm_demo.usd", "v2_frankaFR3_3Fingers.usdz"):
                exists = os.path.isfile(os.path.join(ROOT, f))
                self.say(f"[檢查] {ok(exists)} {f}", None if exists else "err")
            try:
                import cv2, mediapipe  # noqa: E401
                self.say(f"[檢查] OK  opencv {cv2.__version__}、mediapipe {mediapipe.__version__}")
            except ImportError as e:
                self.say(f"[檢查] 缺少 套件：{e}（pip install -r python/mm_gripper/requirements.txt）", "err")
            try:
                from display_layout import discover_monitors
                for i, m in enumerate(discover_monitors(), 1):
                    self.say(f"[檢查] 螢幕 {i}：{m.name} {m.geometry.spec}{'（主螢幕）' if m.primary else ''}")
            except Exception as e:
                self.say(f"[檢查] 螢幕偵測失敗：{e}", "err")
            x, y, w, h = work_area()
            self.say(f"[檢查] 主螢幕可用區域 {w}x{h}+{x}+{y}；分割後 Isaac / 鏡頭 = "
                     + " / ".join(split_geometry(ratio)))
            if src == "mouse" or busy:
                self.say("[檢查] 略過鏡頭測試（滑鼠模式或手勢端正在用鏡頭）")
            else:
                try:
                    from camera_source import CameraSource
                    cam = CameraSource(src)
                    cam.start(timeout=6.0)
                    _, frame = cam.read()
                    cam.stop()
                    self.say(f"[檢查] OK  鏡頭 {src}：{'沒有畫面' if frame is None else f'{frame.shape[1]}x{frame.shape[0]}'}")
                except Exception as e:
                    self.say(f"[檢查] 鏡頭 {src} 打不開：{str(e).splitlines()[0]}", "err")
            self.say("[檢查] ---- 完成 ----", "me")
        threading.Thread(target=work, daemon=True).start()

    def stop_all(self):
        for name, p in list(self.procs.items()):
            if p.poll() is None:
                self.say(f"[面板] 停止 {name}", "me")
                kill_tree(p)

    def on_close(self):
        running = [n for n, p in self.procs.items() if p.poll() is None]
        if running:
            from tkinter import messagebox
            if not messagebox.askyesno("關閉面板", f"還有 {', '.join(running)} 在執行，要一起停止嗎？"):
                return
        self.stop_all()
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser(description="CLAWSMAS 測試面板")
    ap.add_argument("--preview", metavar="SOURCE", help="（面板內部用）只開鏡頭預覽")
    args = ap.parse_args()
    sys.path.insert(0, HERE)
    if args.preview is not None:
        run_preview(args.preview)
        return
    dpi_aware()
    import tkinter as tk
    root = tk.Tk()
    root.tk.call("tk", "scaling", root.winfo_fpixels("1i") / 72.0)   # 高 DPI 螢幕字不要太小
    Launcher(root)
    root.minsize(760, 640)
    root.mainloop()


if __name__ == "__main__":
    main()
