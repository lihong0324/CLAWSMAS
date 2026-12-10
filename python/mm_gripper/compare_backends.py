# ============================================================
# 用同一段錄影比較 MediaPipe / YOLO26 / 結合（離線，不需要 Isaac Sim）
#
#   python compare_backends.py recordings/rec_20261012_153000.avi
#   python compare_backends.py rec.avi --backends mediapipe,fusion     # 只比其中幾個
#   python compare_backends.py rec.avi --max-frames 600                # 只跑前 600 幀（快速看）
#
# 錄影方式：gesture_controller.py 執行中按 V 開始 / 停止（存在 recordings/）。建議 1~2 分鐘，包含：
#   右手張開 / 握拳 / 各手指彎曲、前後左右上下移動、手放遠一點和近一點、左手握拳 / 張開
#
# 每個方法都走完整的手勢處理（濾波、校正檔、防抖死區都跟現場一樣），影片照錄影時的時間戳記重播。比較：
#   追丟     右手偵測率；「別的方法看得到、它看不到」的比例；斷掉超過 0.3 秒（手臂會停）的次數
#   抖動     手的位置（左右 / 上下 / 前後，mm）、夾爪讀數（%）去掉 0.3 秒平均後剩下的跳動
#            （動作本身會貢獻一點，但三個方法看的是同一段動作，可以直接比大小）
#   遠近     手在不同距離時的偵測率
#   速度     每幀處理時間
# 輸出：終端機表格 + <影片名>_compare.png（時間軸圖）+ <影片名>_compare.json
# ============================================================

import argparse
import csv
import json
import os
import time

import cv2
import numpy as np

from gesture_logic import Calibration, GestureMapper, MapperConfig
from hand_geometry import JAWS
from hand_tracker import create_tracker

BACKEND_NAMES = {"mediapipe": "MediaPipe", "yolo": "YOLO26", "fusion": "結合"}
GAP_STOP_SEC = 0.3          # 斷掉超過這麼久，手臂端會停住（同 MapperConfig.lost_grace_sec）
SMOOTH_WIN = 9              # 抖動：跟 9 幀（0.3 秒）置中平均比較
MIN_RUN = 15                # 連續偵測至少這麼多幀才算抖動


def parse_args():
    ap = argparse.ArgumentParser(description="用同一段錄影比較 MediaPipe / YOLO26 / 結合")
    ap.add_argument("video")
    ap.add_argument("--backends", default="mediapipe,yolo,fusion")
    ap.add_argument("--no-mirror", action="store_true", help="錄影時用了 --no-mirror 才加")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--yolo-weights", default=None)
    return ap.parse_args()


def load_timestamps(video, n_hint, fps):
    path = os.path.splitext(video)[0] + ".csv"
    if os.path.isfile(path):
        with open(path) as f:
            return [float(r["t"]) for r in csv.DictReader(f)]
    print(f"[比較] 找不到 {path}，用影片 fps {fps:.1f} 推算時間")
    return [i / fps for i in range(n_hint)]


def run_backend(name, video, ts, mirror, max_frames, yolo_weights):
    tracker = create_tracker(name, yolo_weights)
    mapper = GestureMapper(MapperConfig(), Calibration.load())
    cap = cv2.VideoCapture(video)
    rec = {"det": [], "left": [], "pos": [], "grip": [], "src": [], "ms": []}
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and i >= max_frames) or i >= len(ts):
            break
        if mirror:
            frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        hands = tracker.process(frame, ts[i])
        rec["ms"].append((time.perf_counter() - t0) * 1000)
        mapper.update(hands, w, h, ts[i])
        r = mapper.right
        rec["det"].append(mapper.right_hand is not None)
        rec["left"].append(mapper.left.present)
        rec["pos"].append(r.pos_raw.copy() if (r.pos_raw is not None and mapper.right_hand is not None)
                          else np.full(3, np.nan))
        rec["grip"].append(np.concatenate([r.grip[j] for j in JAWS]))      # A2 A3 B2 B3 C2 C3
        rec["src"].append(getattr(mapper.right_hand, "source", "") if mapper.right_hand is not None else "")
        i += 1
        if i % 300 == 0:
            print(f"  {BACKEND_NAMES[name]}：{i} 幀")
    cap.release()
    tracker.close()
    return {k: np.array(v) for k, v in rec.items()}


def runs(mask):
    """布林陣列 -> [(start, end)) 連續為 True 的區段"""
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i))
            start = None
    return out


def jitter(values, det):
    """在連續偵測的區段裡，訊號減掉置中移動平均後的 RMS（去掉區段頭尾半個視窗）"""
    res = []
    k = SMOOTH_WIN // 2
    kernel = np.ones(SMOOTH_WIN) / SMOOTH_WIN
    for a, b in runs(det):
        if b - a < MIN_RUN:
            continue
        seg = values[a:b]
        sm = np.stack([np.convolve(seg[:, c], kernel, mode="same") for c in range(seg.shape[1])], axis=1)
        res.append((seg - sm)[k:-k])
    if not res:
        return np.full(values.shape[1], np.nan)
    r = np.concatenate(res)
    return np.sqrt(np.nanmean(r ** 2, axis=0))


def main():
    args = parse_args()
    names = [b.strip() for b in args.backends.split(",") if b.strip()]
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"打不開影片 {args.video}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    ts = load_timestamps(args.video, n, fps)
    print(f"[比較] {args.video}：{n} 幀，約 {ts[-1] if ts else 0:.0f} 秒；方法 {', '.join(BACKEND_NAMES[b] for b in names)}")

    data = {}
    for b in names:
        print(f"[比較] 跑 {BACKEND_NAMES[b]} ...")
        data[b] = run_backend(b, args.video, ts, not args.no_mirror, args.max_frames, args.yolo_weights)
    m = min(len(d["det"]) for d in data.values())
    for d in data.values():
        for k in d:
            d[k] = d[k][:m]
    t = np.array(ts[:m])
    dt = np.median(np.diff(t)) if m > 1 else 1 / 30
    union = np.any([d["det"] for d in data.values()], axis=0)
    z_all = np.nanmedian(np.stack([d["pos"][:, 2] for d in data.values()]), axis=0)

    summary = {}
    for b, d in data.items():
        det = d["det"]
        gaps = [(e - s) * dt for s, e in runs(~det & union)]
        pos_j = jitter(d["pos"] * 1000.0, det)                    # mm
        grip_j = jitter(d["grip"] * 100.0, det)                   # %
        bins = {}
        for label, lo, hi in (("近 <45cm", 0, 0.45), ("中 45~70cm", 0.45, 0.70), ("遠 >70cm", 0.70, 9)):
            sel = union & (z_all >= lo) & (z_all < hi)
            bins[label] = (float(det[sel].mean()) if sel.sum() >= 10 else None, int(sel.sum()))
        summary[b] = {
            "det_rate": float(det.mean()),
            "miss_when_others_see": float((~det & union).sum() / max(union.sum(), 1)),
            "gaps_over_stop": int(sum(g > GAP_STOP_SEC for g in gaps)),
            "longest_gap_s": float(max(gaps, default=0.0)),
            "jitter_mm": [float(v) for v in pos_j],
            "grip_jitter_pct": [float(v) for v in grip_j],
            "by_distance": bins,
            "ms_per_frame": float(np.median(d["ms"][5:])) if m > 5 else float("nan"),
            "sources": {s: int((d["src"] == s).sum()) for s in ("both", "mediapipe", "yolo") if (d["src"] == s).any()},
        }

    print(f"\n========== 結果（{m} 幀，有任一方法看到右手的幀 {union.sum()}）==========")
    hdr = f"{'':10s}{'偵測率':>8s}{'別人看得到它漏掉':>12s}{'斷>0.3秒':>9s}{'最長斷':>8s}" \
          f"{'抖動 左右/上下/前後 (mm)':>24s}{'夾爪抖動 根部/末節 (%)':>22s}{'ms/幀':>8s}"
    print(hdr)
    for b, s in summary.items():
        pj, gj = s["jitter_mm"], s["grip_jitter_pct"]
        g2 = np.nanmean(gj[0::2])
        g3 = np.nanmean(gj[1::2])
        print(f"{BACKEND_NAMES[b]:10s}{s['det_rate'] * 100:7.1f}%{s['miss_when_others_see'] * 100:11.1f}%"
              f"{s['gaps_over_stop']:8d}次{s['longest_gap_s']:7.2f}s"
              f"{pj[0]:10.1f} /{pj[1]:5.1f} /{pj[2]:5.1f}{g2:13.1f} /{g3:5.1f}{s['ms_per_frame']:9.1f}")
    print("\n手在不同距離時的偵測率（距離用各方法的中位數估）：")
    for label in ("近 <45cm", "中 45~70cm", "遠 >70cm"):
        cells = []
        for b, s in summary.items():
            v, cnt = s["by_distance"][label]
            cells.append(f"{BACKEND_NAMES[b]} {'—' if v is None else f'{v * 100:.0f}%'}")
        cnt = summary[names[0]]["by_distance"][label][1]
        print(f"  {label:10s}（{cnt} 幀）  " + "   ".join(cells))
    if "fusion" in summary and summary["fusion"]["sources"]:
        src = summary["fusion"]["sources"]
        tot = sum(src.values())
        print("結合的右手來源：" + "、".join(f"{ {'both': '兩個都有', 'mediapipe': '只有 MediaPipe', 'yolo': '只有 YOLO'}[k]} "
                                         f"{v / tot * 100:.0f}%" for k, v in src.items()))
    print("\n怎麼看：偵測率越高、漏掉 / 斷掉越少越好；抖動越小越好（手臂和夾爪越穩）；ms/幀 要小於 33 才跟得上 30 fps。")

    base = os.path.splitext(args.video)[0]
    with open(base + "_compare.json", "w", encoding="utf-8") as f:
        json.dump({"frames": m, "summary": summary}, f, ensure_ascii=False, indent=2)
    plot(base + "_compare.png", t, data, names)
    print(f"\n[比較] 存檔：{base}_compare.png、{base}_compare.json")


def plot(path, t, data, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fp in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "C:/Windows/Fonts/msjh.ttc"):
        if os.path.isfile(fp):
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    colors = {"mediapipe": "#7A9E7E", "yolo": "#C9A39E", "fusion": "#5B7FA6"}
    fig, axes = plt.subplots(5, 1, figsize=(14, 12), sharex=True,
                             gridspec_kw={"height_ratios": [0.8, 1.2, 1.2, 1, 1]})
    for k, b in enumerate(names):
        d = data[b]
        axes[0].fill_between(t, k, k + 0.8, where=d["det"], color=colors[b], step="mid", linewidth=0)
        lab = BACKEND_NAMES[b]
        axes[1].plot(t, d["pos"][:, 2], color=colors[b], lw=1, label=lab)
        axes[2].plot(t, d["pos"][:, 0], color=colors[b], lw=1, label=lab)
        axes[3].plot(t, d["grip"][:, 0] * 100, color=colors[b], lw=1, label=lab)      # A 根部
        axes[4].plot(t, d["grip"][:, 4] * 100, color=colors[b], lw=1, label=lab)      # C 根部
    axes[0].set_yticks([k + 0.4 for k in range(len(names))])
    axes[0].set_yticklabels([BACKEND_NAMES[b] for b in names])
    axes[0].set_title("右手偵測（有顏色 = 有看到）")
    axes[1].set_ylabel("前後 Z (m)")
    axes[2].set_ylabel("左右 X (m)")
    axes[3].set_ylabel("A 爪（食指）根部 %")
    axes[4].set_ylabel("C 爪（拇指）根部 %")
    axes[4].set_xlabel("時間 (s)")
    for ax in axes[1:]:
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
