# ============================================================
# 辨識耐受度測試：用同一段錄影，人工把畫面「變暗」/「手變小」，看 MediaPipe 撐到哪裡（離線，不需要 Isaac Sim）
#
#   python robustness_test.py recordings/rec_20261012_194613.avi
#   python robustness_test.py rec.avi --only dark          # 只測暗處
#   python robustness_test.py rec.avi --only small         # 只測小手
#   python robustness_test.py rec.avi --max-frames 300 --jobs 4
#
# 暗處（dark xN = 進光量只剩 1/N）：模擬相機感光元件，不是單純把畫面調暗
#   畫面轉回線性亮度 -> 光子數變 1/N -> 加光子散粒雜訊 + 讀出雜訊 -> 相機自動增益（最多 MAX_GAIN 倍，
#   超過就真的變暗）-> 轉回 sRGB -> JPEG 壓縮（跟 DroidCam 串流一樣）
#   暗的程度是「相對錄影當時的燈光」：錄影時在一般室內燈下，x8 大約是只開一盞小燈、x32 以上接近只有螢幕光
# 小手（small s = 手在畫面上的大小變成 s 倍）：整個畫面縮小 s 倍、放在原尺寸畫面中間（周圍補畫面平均色）
#   = 手在畫面上的像素變少。小朋友的手大約是大人的 0.65~0.8 倍（年紀越小越小），
#   在同樣距離下就是 small 0.65~0.8；另外會把結果依「手掌像素長度」分組，換算成實際距離見輸出說明
#   限制：只模擬「手比較小」，沒有模擬小朋友手指比例不同（相對比較短）、手比較肉
#
# 比較基準 = 原始錄影的 MediaPipe 結果（不是人工標註），每個條件都走完整的手勢處理（濾波、校正檔都跟現場一樣）：
#   找到率   原始畫面看得到右手的幀，變暗 / 變小後還看得到的比例
#   斷>0.3秒 斷掉超過 0.3 秒（手臂會停）的次數
#   關鍵點偏移 21 點跟原始結果差多少（以手掌長度為 100%）
#   夾爪誤差 夾爪讀數跟原始結果差多少（%），會直接反映在夾爪開合上
#   夾爪抖動 夾爪讀數去掉 0.3 秒平均後的跳動（%）
# 輸出：終端機表格 + <影片名>_robust.png（曲線）+ <影片名>_robust_samples.jpg（每個條件的畫面範例）+ <影片名>_robust.json
#       + 即時比較影片（--no-video 不做）：<影片名>_robust_dark.mp4 / _small.mp4 / _combo.mp4
#         每格一個條件，同一時間播放：畫面 + 偵測到的手骨架、找到 / 跟丟、累計找到率、畫面亮度、
#         底部最近 10 秒的偵測時間軸（綠 = 找到、紅 = 原始看得到它卻跟丟）；最後一格是各條件的累計找到率長條圖
# ============================================================

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from compare_backends import GAP_STOP_SEC, jitter, load_timestamps, runs
from gesture_logic import Calibration, GestureMapper, MapperConfig
from hand_geometry import HAND_CONNECTIONS, JAWS, focal_px
from hand_tracker import create_tracker

FULL_WELL = 2000.0     # 原始畫面最亮處（255）的光子數；手機 / 網路攝影機小像素加上色調曲線，大約這個量級（--full-well 可改）
READ_NOISE = 3.0       # 讀出雜訊（電子數）
MAX_GAIN = 16.0        # 相機自動增益上限（約 24 dB）；進光量少於 1/16 之後畫面就真的變暗
JPEG_QUALITY = 80

DARK_LEVELS = (4, 16, 32, 64, 128, 256)
SMALL_LEVELS = (0.8, 0.7, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15)
COMBO = ((0.7, 32), (0.7, 64), (0.5, 64))          # 小手 + 暗處 一起
TILE_W, TILE_H = 480, 270                          # 比較影片每一格的大小
STRIP_SEC = 10.0                                   # 每格底部時間軸顯示最近幾秒


def parse_args():
    ap = argparse.ArgumentParser(description="人工變暗 / 手變小，測 MediaPipe 的辨識耐受度")
    ap.add_argument("video")
    ap.add_argument("--only", choices=("dark", "small", "combo"), default=None, help="只測其中一類")
    ap.add_argument("--no-mirror", action="store_true", help="錄影時用了 --no-mirror 才加")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=4, help="同時跑幾個條件（每個條件一個 MediaPipe）")
    ap.add_argument("--hfov", type=float, default=MapperConfig.hfov_deg, help="相機水平視角，換算距離用")
    ap.add_argument("--full-well", type=float, default=FULL_WELL, help="越小 = 暗處雜訊越多（相機越差）")
    ap.add_argument("--no-video", action="store_true", help="不要輸出即時比較影片")
    return ap.parse_args()


# ------------------------------------------------------------
# 條件
# ------------------------------------------------------------
def build_conditions(only):
    conds = [{"name": "原始", "kind": "base", "dark": 1, "scale": 1.0}]
    if only in (None, "dark"):
        conds += [{"name": f"暗 x{n}", "kind": "dark", "dark": n, "scale": 1.0} for n in DARK_LEVELS]
    if only in (None, "small"):
        conds += [{"name": f"小手 {s:.2f}", "kind": "small", "dark": 1, "scale": s} for s in SMALL_LEVELS]
    if only in (None, "combo"):
        conds += [{"name": f"小手 {s:.2f}+暗 x{n}", "kind": "combo", "dark": n, "scale": s} for s, n in COMBO]
    return conds


def darken(frame, n, rng, full_well=FULL_WELL):
    """進光量變 1/n：線性亮度 -> 光子 -> 散粒 + 讀出雜訊 -> 自動增益 -> sRGB -> JPEG"""
    if n <= 1:
        return frame
    lin = (frame.astype(np.float32) / 255.0) ** 2.2
    electrons = rng.poisson(lin * (full_well / n)).astype(np.float32)
    electrons += rng.normal(0.0, READ_NOISE, size=lin.shape).astype(np.float32)
    gain = min(float(n), MAX_GAIN)
    out = np.clip(electrons * gain / full_well, 0.0, 1.0) ** (1 / 2.2)
    out = (out * 255.0 + 0.5).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def shrink(frame, s):
    """整個畫面縮小 s 倍放在中間（周圍補畫面平均色）；回傳 (新畫面, 偏移)：原始座標 = (新座標 - 偏移) / s"""
    if s >= 1.0:
        return frame, np.zeros(2)
    h, w = frame.shape[:2]
    sw, sh = int(round(w * s)), int(round(h * s))
    small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
    left, top = (w - sw) // 2, (h - sh) // 2
    fill = [float(v) for v in frame.reshape(-1, 3).mean(axis=0)]
    out = cv2.copyMakeBorder(small, top, h - sh - top, left, w - sw - left, cv2.BORDER_CONSTANT, value=fill)
    return out, np.array([left, top], dtype=float)


def degrade(frame, cond, rng):
    """先縮小再變暗（雜訊是加在相機看到的畫面上）"""
    out, off = shrink(frame, cond["scale"])
    return darken(out, cond["dark"], rng, cond.get("full_well", FULL_WELL)), off


# ------------------------------------------------------------
# 跑一個條件
# ------------------------------------------------------------
def draw_hands(tile, hands, sx, sy):
    """偵測到的手骨架（變暗 / 變小後畫面上的座標）畫到比較影片的小格上"""
    for hd in hands:
        p = np.round(hd.landmarks[:, :2] * (sx, sy)).astype(int)
        for a, b in HAND_CONNECTIONS:
            cv2.line(tile, tuple(p[a]), tuple(p[b]), (120, 230, 140), 1, cv2.LINE_AA)
        for q in p:
            cv2.circle(tile, tuple(q), 2, (60, 200, 255), -1, cv2.LINE_AA)


def run_condition(cond, video, ts, mirror, max_frames, tile_path=None):
    """tile_path：順便把每一幀（變暗 / 變小後 + 手骨架）縮小存成影片，給 make_compare_video 拼成比較影片"""
    tracker = create_tracker("mediapipe")
    mapper = GestureMapper(MapperConfig(), Calibration.load())
    rng = np.random.default_rng(0)
    cap = cv2.VideoCapture(video)
    s = cond["scale"]
    rec = {"det": [], "lm": [], "grip": [], "palm_px": [], "luma": [], "ms": []}
    writer = None
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and i >= max_frames) or i >= len(ts):
            break
        if mirror:
            frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        img, off = degrade(frame, cond, rng)
        rec["luma"].append(float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()))
        t0 = time.perf_counter()
        hands = tracker.process(img, ts[i])
        rec["ms"].append((time.perf_counter() - t0) * 1000)
        if tile_path:
            if writer is None:
                writer = cv2.VideoWriter(tile_path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (TILE_W, TILE_H))
            tile = cv2.resize(img, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
            draw_hands(tile, hands, TILE_W / w, TILE_H / h)
            writer.write(tile)
        palm_px = np.nan
        for hd in hands:                        # 換回原始畫面的座標：手勢處理看到的幾何跟原始一樣，只比辨識品質
            hd.landmarks = hd.landmarks.copy()
            hd.landmarks[:, :2] = (hd.landmarks[:, :2] - off) / s
            hd.landmarks[:, 2] = hd.landmarks[:, 2] / s
        mapper.update(hands, w, h, ts[i])
        rh = mapper.right_hand
        rec["det"].append(rh is not None)
        if rh is not None:
            lm = rh.landmarks
            palm_px = float(np.linalg.norm(lm[0, :2] - lm[9, :2])) * s     # 變小後畫面上的手掌長度
            rec["lm"].append(lm[:, :2].copy())
        else:
            rec["lm"].append(np.full((21, 2), np.nan))
        rec["palm_px"].append(palm_px)
        rec["grip"].append(np.concatenate([mapper.right.grip[j] for j in JAWS]))
        i += 1
    cap.release()
    tracker.close()
    if writer is not None:
        writer.release()
    print(f"  完成 {cond['name']}（{i} 幀）", flush=True)
    return {k: np.array(v) for k, v in rec.items()}


# ------------------------------------------------------------
# 統計
# ------------------------------------------------------------
def summarize(cond, d, base, dt):
    det, bdet = d["det"], base["det"]
    both = det & bdet
    palm_base = np.linalg.norm(base["lm"][:, 0] - base["lm"][:, 9], axis=1)
    lm_err = np.linalg.norm(d["lm"] - base["lm"], axis=2).mean(axis=1) / palm_base     # 每幀 21 點平均偏移 / 手掌長度
    grip_err = np.abs(d["grip"] - base["grip"]).mean(axis=1) * 100
    gaps = [(e - s) * dt for s, e in runs(~det & bdet)]
    gj = jitter(d["grip"] * 100.0, det)
    return {
        "name": cond["name"], "kind": cond["kind"], "dark": cond["dark"], "scale": cond["scale"],
        "recall": float(both.sum() / max(bdet.sum(), 1)),
        "det_rate": float(det.mean()),
        "gaps_over_stop": int(sum(g > GAP_STOP_SEC for g in gaps)),
        "longest_gap_s": float(max(gaps, default=0.0)),
        "lm_err_pct": float(np.nanmedian(lm_err[both]) * 100) if both.any() else None,
        "lm_err_p90_pct": float(np.nanpercentile(lm_err[both], 90) * 100) if both.any() else None,
        "grip_err_pct": float(np.mean(grip_err[both])) if both.any() else None,
        "grip_jitter_pct": float(np.nanmean(gj)) if np.isfinite(gj).any() else None,
        "palm_px": float(np.nanmedian(d["palm_px"])) if np.isfinite(d["palm_px"]).any() else None,
        "luma": float(np.mean(d["luma"])),
        "ms_per_frame": float(np.median(d["ms"][5:])),
    }


def recall_by_palm_px(results, base, bins):
    """所有「只有變小」的條件合在一起，依原始畫面的手掌長度 x 縮放倍率（= 實際在畫面上的大小）分組算找到率"""
    palm0 = np.linalg.norm(base["lm"][:, 0] - base["lm"][:, 9], axis=1)
    size, hit = [], []
    for cond, d in results:
        if cond["kind"] not in ("base", "small"):
            continue
        sel = base["det"]
        size.append(palm0[sel] * cond["scale"])
        hit.append(d["det"][sel])
    size, hit = np.concatenate(size), np.concatenate(hit)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (size >= lo) & (size < hi)
        out.append((lo, hi, float(hit[m].mean()) if m.sum() >= 30 else None, int(m.sum())))
    return out


# ------------------------------------------------------------
# 輸出
# ------------------------------------------------------------
def print_table(summary):
    print(f"\n{'':18s}{'找到率':>7s}{'斷>0.3秒':>9s}{'最長斷':>8s}{'關鍵點偏移 中位/90%':>18s}"
          f"{'夾爪誤差':>9s}{'夾爪抖動':>9s}{'手掌px':>8s}{'畫面亮度':>9s}")
    for s in summary:
        lm = "—" if s["lm_err_pct"] is None else f"{s['lm_err_pct']:5.1f}% /{s['lm_err_p90_pct']:5.1f}%"
        ge = "—" if s["grip_err_pct"] is None else f"{s['grip_err_pct']:5.1f}%"
        px = "—" if s["palm_px"] is None else f"{s['palm_px']:.0f}"
        gj = "—" if s["grip_jitter_pct"] is None else f"{s['grip_jitter_pct']:.1f}%"
        print(f"{s['name']:18s}{s['recall'] * 100:6.1f}%{s['gaps_over_stop']:7d}次{s['longest_gap_s']:7.2f}s"
              f"{lm:>20s}{ge:>10s}{gj:>9s}{px:>9s}{s['luma']:10.0f}")


def save_samples(path, video, conds, mirror, frame_idx):
    """每個條件同一幀的畫面範例，排成一張圖"""
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return
    if mirror:
        frame = cv2.flip(frame, 1)
    tiles = []
    for c in conds:
        img, _ = degrade(frame, c, np.random.default_rng(0))
        img = cv2.resize(img, (480, 270), interpolation=cv2.INTER_AREA)
        cv2.rectangle(img, (0, 0), (480, 30), (0, 0, 0), -1)
        label = " ".join(p for p in ("base" if c["kind"] == "base" else "",
                                     f"small s={c['scale']}" if c["scale"] < 1 else "",
                                     f"dark x{c['dark']}" if c["dark"] > 1 else "") if p)
        cv2.putText(img, label, (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(img)
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
    cv2.imwrite(path, grid, [cv2.IMWRITE_JPEG_QUALITY, 85])


def plot(path, summary, by_px, hfov, width):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fp in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",):
        if os.path.isfile(fp):
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    base = summary[0]

    dark = [base] + [s for s in summary if s["kind"] == "dark"]
    if len(dark) > 1:
        x = [s["dark"] for s in dark]
        ax = axes[0]
        ax.plot(x, [s["recall"] * 100 for s in dark], "o-", color="#5B7FA6", label="找到率 %")
        ax.plot(x, [s["grip_err_pct"] or np.nan for s in dark], "s--", color="#C9A39E", label="夾爪誤差 %")
        ax.plot(x, [s["lm_err_pct"] or np.nan for s in dark], "^:", color="#7A9E7E", label="關鍵點偏移 %")
        ax.set_xscale("log", base=2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"x{v}" for v in x])
        ax.axvline(MAX_GAIN, color="#999", lw=0.8)
        ax.text(MAX_GAIN, 30, " 增益用完\n 畫面開始變暗", fontsize=8, color="#666")
        ax.set_xlabel("進光量變成 1/N（相對錄影當時）")
        ax.set_title("暗處")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    small = [base] + [s for s in summary if s["kind"] == "small"]
    if len(small) > 1:
        x = [s["scale"] for s in small]
        ax = axes[1]
        ax.plot(x, [s["recall"] * 100 for s in small], "o-", color="#5B7FA6", label="找到率 %")
        ax.plot(x, [s["grip_err_pct"] or np.nan for s in small], "s--", color="#C9A39E", label="夾爪誤差 %")
        ax.plot(x, [s["lm_err_pct"] or np.nan for s in small], "^:", color="#7A9E7E", label="關鍵點偏移 %")
        ax.axvspan(0.65, 0.8, color="#F2E3C6", alpha=0.6, label="小朋友（同距離）")
        ax.invert_xaxis()
        ax.set_xlabel("手在畫面上的大小（倍）")
        ax.set_title("小手")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    if by_px:
        ax = axes[2]
        mids = [(lo + hi) / 2 for lo, hi, v, n in by_px if v is not None]
        vals = [v * 100 for lo, hi, v, n in by_px if v is not None]
        ax.plot(mids, vals, "o-", color="#5B7FA6")
        ax.set_xlabel("手掌長度（手腕到中指根部，像素）")
        ax.set_ylabel("找到率 %")
        ax.set_title(f"找到率 vs 手在畫面上的大小（{width}px 寬、視角 {hfov:.0f}°）")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
        f = focal_px(width, hfov)
        for d_cm in (40, 60, 80, 100, 130, 170):           # 小朋友手掌 6.5 cm 在這個距離時的像素長度
            px = f * 0.065 / (d_cm / 100)
            if mids and min(mids) <= px <= max(mids):
                ax.axvline(px, color="#ccc", lw=0.6)
                ax.text(px, 3, f"{d_cm}cm", fontsize=7, color="#888", ha="center")
        ax.set_xlabel("手掌長度（手腕到中指根部，像素）；灰線 = 小朋友手掌 6.5 cm 在該距離")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------
# 即時比較影片
# ------------------------------------------------------------
GREEN, RED, GREY = (124, 181, 122), (90, 90, 214), (90, 90, 90)


def make_compare_video(path, idx, conds, data, base, tile_paths, fps, text):
    """idx：要放進這支影片的條件（第 0 個是原始）；每格同一時間播放，最後一格是累計找到率長條圖"""
    n = len(idx) + 1
    cols = 4 if n >= 7 else (3 if n >= 5 else 2)
    rows = -(-n // cols)
    m = len(base["det"])
    bdet = base["det"]
    bcum = np.cumsum(bdet)
    caps = [cv2.VideoCapture(tile_paths[k]) for k in idx]
    hits = [np.cumsum(data[k]["det"] & bdet) for k in idx]
    colors = [np.where(data[k]["det"][:, None], GREEN, np.where(bdet[:, None], RED, GREY)).astype(np.uint8)
              for k in idx]
    strip_n = max(int(STRIP_SEC * fps), 2)
    tmp = path + ".tmp.mp4"
    writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (cols * TILE_W, rows * TILE_H))
    for i in range(m):
        canvas = np.zeros((rows * TILE_H, cols * TILE_W, 3), np.uint8)
        rates = []
        for j, (k, cap) in enumerate(zip(idx, caps)):
            ok, tile = cap.read()
            if not ok:
                tile = np.zeros((TILE_H, TILE_W, 3), np.uint8)
            d = data[k]
            rate = hits[j][i] / max(bcum[i], 1)
            rates.append(rate)
            found = bool(d["det"][i])
            cv2.rectangle(tile, (0, 0), (TILE_W, 34), (40, 38, 37), -1)
            text.put(tile, conds[k]["name"], (8, 17), 18, (237, 230, 218), "lm", "regular")
            text.put(tile, f"亮度 {d['luma'][i]:.0f}", (TILE_W - 8, 17), 15, (169, 163, 154), "rm")
            label, col = ("找到", GREEN) if found else (("跟丟", RED) if bdet[i] else ("沒有手", GREY))
            cv2.rectangle(tile, (6, TILE_H - 50), (86, TILE_H - 20), col, -1)
            text.put(tile, label, (46, TILE_H - 35), 16, (255, 255, 255), "cm", "regular")
            text.put(tile, f"累計找到率 {rate * 100:.0f}%", (TILE_W - 8, TILE_H - 35), 16, (237, 230, 218), "rm")
            pos = np.linspace(i - strip_n + 1, i, TILE_W).astype(int)
            strip = colors[j][np.clip(pos, 0, m - 1)]
            strip[pos < 0] = 0
            tile[TILE_H - 12:TILE_H] = strip[None, :, :]
            canvas[(j // cols) * TILE_H:(j // cols + 1) * TILE_H, (j % cols) * TILE_W:(j % cols + 1) * TILE_W] = tile
        # 最後一格：累計找到率長條圖
        r, c = divmod(len(idx), cols)
        panel = canvas[r * TILE_H:(r + 1) * TILE_H, c * TILE_W:(c + 1) * TILE_W]
        panel[:] = (59, 56, 54)
        text.put(panel, "累計找到率（原始看得到右手的幀）", (10, 16), 15, (237, 230, 218), "lm", "regular")
        bar_h = min(26, (TILE_H - 40) // len(idx))
        for j, (k, rate) in enumerate(zip(idx, rates)):
            y = 34 + j * bar_h
            col = GREEN if rate >= 0.95 else ((122, 196, 216) if rate >= 0.8 else RED)
            x0, x1 = 130, TILE_W - 60
            cv2.rectangle(panel, (x0, y + 3), (x1, y + bar_h - 3), (80, 76, 73), -1)
            cv2.rectangle(panel, (x0, y + 3), (x0 + int((x1 - x0) * rate), y + bar_h - 3), col, -1)
            text.put(panel, conds[k]["name"], (x0 - 6, y + bar_h // 2), 13, (237, 230, 218), "rm")
            text.put(panel, f"{rate * 100:.0f}%", (x1 + 6, y + bar_h // 2), 13, (237, 230, 218), "lm")
        text.put(panel, f"{i / fps:5.1f} s", (TILE_W - 8, TILE_H - 10), 13, (169, 163, 154), "rb")
        writer.write(canvas)
    writer.release()
    for cap in caps:
        cap.release()
    # OpenCV 只能寫 mp4v，很多播放器 / 瀏覽器不支援；有 ffmpeg 就轉成 H.264
    if shutil.which("ffmpeg"):
        res = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                              "-crf", "23", path], capture_output=True)
        if res.returncode == 0:
            os.remove(tmp)
            return
    os.replace(tmp, path)


def main():
    args = parse_args()
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"打不開影片 {args.video}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()
    ts = load_timestamps(args.video, n, fps)
    conds = build_conditions(args.only)
    for c in conds:
        c["full_well"] = args.full_well
    mirror = not args.no_mirror
    print(f"[耐受度] {args.video}：{n} 幀；{len(conds)} 個條件，同時跑 {args.jobs} 個")

    tile_dir = None if args.no_video else tempfile.mkdtemp(prefix="robust_tiles_")
    tile_paths = [None if tile_dir is None else os.path.join(tile_dir, f"{k}.avi") for k in range(len(conds))]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = [pool.submit(run_condition, c, args.video, ts, mirror, args.max_frames, tp)
                for c, tp in zip(conds, tile_paths)]
        data = [f.result() for f in futs]
    m = min(len(d["det"]) for d in data)
    for d in data:
        for k in d:
            d[k] = d[k][:m]
    dt = float(np.median(np.diff(ts[:m]))) if m > 1 else 1 / 30
    base = data[0]
    summary = [summarize(c, d, base, dt) for c, d in zip(conds, data)]
    bins = [10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 130, 170, 220]
    by_px = recall_by_palm_px(list(zip(conds, data)), base, bins) if any(c["kind"] == "small" for c in conds) else []

    print(f"\n========== 結果（{m} 幀，原始畫面看得到右手 {int(base['det'].sum())} 幀）==========")
    print_table(summary)
    if by_px:
        print("\n找到率 vs 手掌在畫面上的長度（像素；1280 寬）：")
        f = focal_px(width, args.hfov)
        for lo, hi, v, cnt in by_px:
            if v is None:
                continue
            d_kid = f * 0.065 / ((lo + hi) / 2) * 100
            print(f"  {lo:4d}~{hi:<4d}px  {v * 100:5.1f}%（{cnt} 幀）  ≈ 小朋友手掌 6.5 cm 在 {d_kid:.0f} cm")
    print("\n怎麼看：找到率掉到 95% 以下、或「斷>0.3秒」開始出現，玩的時候就會感覺手臂一頓一頓；"
          "夾爪誤差 > 10% 會感覺夾爪自己開合。\n"
          "暗處的倍數是相對錄影當時的燈光；畫面亮度（0~255）可以跟實際暗處的相機畫面對照。")

    base_name = os.path.splitext(args.video)[0]
    with open(base_name + "_robust.json", "w", encoding="utf-8") as fp:
        json.dump({"frames": m, "summary": summary,
                   "recall_by_palm_px": [{"lo": lo, "hi": hi, "recall": v, "frames": c} for lo, hi, v, c in by_px]},
                  fp, ensure_ascii=False, indent=2)
    plot(base_name + "_robust.png", summary, by_px, args.hfov, width)
    det_idx = np.flatnonzero(base["det"])
    save_samples(base_name + "_robust_samples.jpg", args.video, conds, mirror,
                 int(det_idx[len(det_idx) // 2]) if len(det_idx) else 0)
    print(f"\n[耐受度] 存檔：{base_name}_robust.png、{base_name}_robust_samples.jpg、{base_name}_robust.json")

    if tile_dir is not None:
        from hud import TextRenderer
        text = TextRenderer()
        play_fps = (m - 1) / max(ts[m - 1] - ts[0], 1e-6) if m > 1 else 30.0     # 照錄影的實際速度播放
        for kind in ("dark", "small", "combo"):
            idx = [0] + [k for k, c in enumerate(conds) if c["kind"] == kind]
            if len(idx) < 2:
                continue
            out = f"{base_name}_robust_{kind}.mp4"
            print(f"[耐受度] 輸出比較影片 {out} ...", flush=True)
            make_compare_video(out, idx, conds, data, base, tile_paths, play_fps, text)
        shutil.rmtree(tile_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
