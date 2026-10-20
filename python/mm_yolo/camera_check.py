# ============================================================
# 相機檢查：找出「畫面卡頓 / x 秒沒有新畫面」是哪一段造成的（不需要 Isaac Sim）
#
#   python camera_check.py                          # 預設 DroidCam（camera_source.DEFAULT_SOURCE）
#   python camera_check.py --source 192.168.1.23    # 其他手機
#   python camera_check.py --seconds 20             # 每個階段量久一點
#
# 依序量三個階段（DroidCam 同時只能一個連線，所以要分開量），同時在背景 ping 手機：
#   1. 原始串流   直接讀 HTTP、自己數 JPEG（不經過 OpenCV）= 手機實際送出的速度，其他階段不可能比它好
#   2. OpenCV     現在手勢程式的讀法（cv2.VideoCapture）+ 主迴圈跑 MediaPipe，跟實際使用一樣
#   3. MJPEG      新的讀法（--reader mjpeg：自己讀 HTTP、只解碼最新一張）+ MediaPipe
# 最後比對：哪一段開始卡 -> 問題在哪裡，並給出建議。
# 量測期間不用比手勢，手放不放在畫面裡都可以（畫面裡有手的話 MediaPipe 負載比較接近實際）。
# ============================================================

import argparse
import re
import subprocess
import threading
import time

import numpy as np

from camera_source import DEFAULT_SOURCE, CameraSource, MjpegProbe, resolve_source

STALL_PAUSE = 0.3     # 超過這麼久沒新畫面：手臂會頓一下
STALL_BIG = 0.6       # 明顯卡頓（感覺得到手臂停住）
STALL_RELEASE = 1.5   # 超過這麼久：手勢程式判定相機斷線、放開離合（gesture_controller.CAMERA_STALE_SEC）


def parse_args():
    ap = argparse.ArgumentParser(description="找出相機畫面卡頓的原因")
    ap.add_argument("--source", default=DEFAULT_SOURCE)
    ap.add_argument("--seconds", type=float, default=15.0, help="每個階段量幾秒")
    ap.add_argument("--no-model", action="store_true", help="階段 2 / 3 不跑 MediaPipe（只量讀取）")
    return ap.parse_args()


def stats(times, duration):
    """抵達時間 -> 統計（fps、間隔、卡頓次數、卡住的時間比例）"""
    t = np.asarray(times, dtype=float)
    if len(t) < 2:
        return {"n": len(t), "fps": 0.0, "med_ms": float("nan"), "p90_ms": float("nan"), "max_s": duration,
                "pause": 0, "big": 0, "release": 0, "stalled_pct": 100.0}
    d = np.diff(t)
    return {
        "n": len(t),
        "fps": (len(t) - 1) / max(t[-1] - t[0], 1e-6),
        "med_ms": float(np.median(d) * 1000), "p90_ms": float(np.percentile(d, 90) * 1000),
        "max_s": float(d.max()),
        "pause": int((d > STALL_PAUSE).sum()), "big": int((d > STALL_BIG).sum()),
        "release": int((d > STALL_RELEASE).sum()),
        "stalled_pct": float(d[d > STALL_PAUSE].sum() / max(t[-1] - t[0], 1e-6) * 100),
    }


class Pinger:
    """背景 ping 手機（每 0.2 秒一次），統計延遲與掉包"""

    def __init__(self, host):
        self.host = host
        self.rtts, self.sent, self.proc = [], 0, None
        self._thread = None

    def start(self):
        try:
            self.proc = subprocess.Popen(["ping", "-i", "0.2", "-W", "1", self.host], stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, text=True)
        except FileNotFoundError:
            print("[檢查] 找不到 ping 指令，略過網路量測")
            return self
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()
        return self

    def _read(self):
        for line in self.proc.stdout:
            m = re.search(r"icmp_seq=(\d+).*time=([\d.]+)", line)
            if m:
                self.sent = max(self.sent, int(m.group(1)))
                self.rtts.append(float(m.group(2)))
            m = re.search(r"icmp_seq=(\d+)", line)
            if m:
                self.sent = max(self.sent, int(m.group(1)))

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self._thread is not None:
            self._thread.join(timeout=1)
        r = np.array(self.rtts) if self.rtts else np.array([np.nan])
        sent = max(self.sent, len(self.rtts))
        return {"sent": sent, "loss_pct": (1 - len(self.rtts) / sent) * 100 if sent else float("nan"),
                "med_ms": float(np.nanmedian(r)), "p95_ms": float(np.nanpercentile(r, 95)), "max_ms": float(np.nanmax(r)),
                "over_100": int((r > 100).sum())}


def run_app_like(source, reader, seconds, tracker):
    """跟手勢程式一樣：背景執行緒讀相機，主迴圈拿最新一張跑 MediaPipe。回傳 (相機抵達時間, 主迴圈統計)"""
    cam = CameraSource(source, reader=reader).start()
    last_fid, last_change = -1, time.monotonic()
    processed, skipped, longest_wait = 0, 0, 0.0
    t_end = time.monotonic() + seconds
    t_start = time.monotonic()
    proc_ms = []
    while time.monotonic() < t_end:
        fid, frame = cam.read()
        now = time.monotonic()
        if fid != last_fid:
            if last_fid >= 0:
                skipped += max(fid - last_fid - 1, 0)
            longest_wait = max(longest_wait, now - last_change)
            last_fid, last_change = fid, now
            if tracker is not None:
                t0 = time.perf_counter()
                tracker.process(frame.copy())
                proc_ms.append((time.perf_counter() - t0) * 1000)
            processed += 1
        else:
            time.sleep(0.003)
    arrivals = [a for a in cam.arrivals if a >= t_start]
    cam.stop()
    return arrivals, {"processed": processed, "skipped": skipped, "longest_wait": longest_wait,
                      "proc_ms": float(np.median(proc_ms)) if proc_ms else float("nan")}


def fmt(s):
    return (f"{s['fps']:5.1f} fps   間隔中位數 {s['med_ms']:4.0f} ms / p90 {s['p90_ms']:4.0f} ms   最長 {s['max_s']:4.2f} s   "
            f"卡>0.3s {s['pause']:3d} 次   >0.6s {s['big']:3d} 次   >1.5s（放開離合）{s['release']:3d} 次   "
            f"卡住時間 {s['stalled_pct']:4.1f}%")


def main():
    args = parse_args()
    src = resolve_source(args.source)
    is_http = str(src).startswith("http")
    host = re.match(r"https?://([^:/]+)", str(src)).group(1) if is_http else None
    print(f"[檢查] 相機 {src}，每個階段 {args.seconds:.0f} 秒" + ("" if is_http else "（不是網路串流：只量 OpenCV 讀取）"))

    tracker = None
    if not args.no_model:
        from hand_tracker import MediaPipeTracker
        tracker = MediaPipeTracker(num_hands=2)
    pinger = Pinger(host).start() if host else None
    results = {}

    if is_http:
        print("\n[1/3] 原始串流（直接讀 HTTP，不經過 OpenCV）...")
        times, err = MjpegProbe(src).run(args.seconds)
        results["raw"] = stats(times, args.seconds)
        print("      " + fmt(results["raw"]) + (f"\n      ⚠️ {err}" if err else ""))
        time.sleep(1.0)                                    # DroidCam 釋放上一個連線

    phases = [("opencv", "[2/3] OpenCV 讀取 + MediaPipe（現在的做法）")]
    if is_http:
        phases.append(("mjpeg", "[3/3] MJPEG 讀取 + MediaPipe（--reader mjpeg）"))
    for reader, title in phases:
        print(f"\n{title} ...")
        try:
            arr, app = run_app_like(args.source, reader, args.seconds, tracker)
        except RuntimeError as e:
            print(f"      ❌ {e}")
            continue
        results[reader] = stats(arr, args.seconds)
        results[reader + "_app"] = app
        print("      相機收到   " + fmt(results[reader]))
        print(f"      主迴圈     處理 {app['processed']} 幀、跳過 {app['skipped']} 幀（來不及處理）、"
              f"最長等新畫面 {app['longest_wait']:.2f} s" + ("" if np.isnan(app["proc_ms"]) else
                                                        f"、MediaPipe 每幀 {app['proc_ms']:.0f} ms"))
        time.sleep(1.0)

    net = pinger.stop() if pinger else None
    if net:
        print(f"\n[網路] ping {host}：{net['sent']} 次，掉包 {net['loss_pct']:.1f}%，延遲中位數 {net['med_ms']:.0f} ms、"
              f"p95 {net['p95_ms']:.0f} ms、最長 {net['max_ms']:.0f} ms，超過 100 ms 的 {net['over_100']} 次")
    if tracker is not None:
        tracker.close()
    verdict(results, net)


def verdict(r, net):
    print("\n========== 判斷 ==========")
    bad = lambda s: s is not None and (s["big"] >= 2 or s["stalled_pct"] > 5 or s["fps"] < 15)
    raw, cv, mj = r.get("raw"), r.get("opencv"), r.get("mjpeg")
    net_bad = net is not None and (net["loss_pct"] > 2 or net["p95_ms"] > 100 or net["max_ms"] > 500)
    if raw is not None and bad(raw):
        print("❌ 手機送出來的原始串流本身就在卡（還沒經過任何處理）-> 問題在電腦以外")
        if net_bad:
            print("   ping 也有掉包 / 延遲飆高 -> Wi-Fi 不穩。建議：")
            print("   • 手機和電腦連同一台路由器的 5 GHz、手機靠近路由器；電腦用有線網路更好")
            print("   • 或改用 USB：DroidCam 電腦端程式 + USB 線（adb），用 --source /dev/videoN（不走 Wi-Fi）")
        else:
            print("   ping 正常 -> 比較像手機端：手機發熱降頻、省電模式、DroidCam 在背景被限制。建議：")
            print("   • 手機接電源、關省電模式、DroidCam 保持在前景、螢幕不要自動關")
            print("   • DroidCam App 把解析度降到 640x480（資料量少很多，Wi-Fi 比較跟得上）")
            print("   • 或改用 USB 連線（--source /dev/videoN）")
    elif cv is not None and bad(cv) and mj is not None and not bad(mj):
        print("❌ 手機送得很順，但 OpenCV 的讀法會卡；新的 MJPEG 讀法正常 -> 改用 --reader mjpeg：")
        print("   python gesture_controller.py --reader mjpeg")
    elif cv is not None and bad(cv) and (mj is None or bad(mj)):
        print("❌ 手機送得很順，但兩種讀法都會卡 -> 電腦端處理不過來（CPU 被其他程式佔用？）")
        print("   看看 top / 系統監視器，關掉其他吃 CPU 的程式再測一次")
    else:
        print("✅ 這次量測沒有明顯卡頓。如果實際使用時還是會卡，可能是時好時壞（Wi-Fi 干擾、手機發熱）：")
        print("   多測幾次，或在出現「x 秒沒有新畫面」的當下再跑一次這個工具")
    if cv is not None and mj is not None and not bad(mj) and mj["fps"] > cv["fps"] * 1.15:
        print(f"   另外 MJPEG 讀法比 OpenCV 快（{mj['fps']:.0f} vs {cv['fps']:.0f} fps），可以考慮固定用 --reader mjpeg")


if __name__ == "__main__":
    main()
