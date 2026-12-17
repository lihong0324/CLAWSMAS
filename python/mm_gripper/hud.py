# ============================================================
# 相機畫面上的 HUD（OpenCV 畫圖形 + PIL 畫中文字），配色沿用 mm_class 的莫蘭迪色系
#
#   左上：離合狀態（左手握拳 = 手臂跟隨）+ 左手視角搖桿（比食指時出現在手的位置）
#   右手：骨架 + 手掌深度圈（圈越大 = 手越近）；離合時從起點畫一條線到手掌
#   預設位置圓圈：手離開畫面再回來，要先放回圓圈（右手 = 右邊中間、左手 = 左邊中間）才重新生效
#   右下：手臂位移（左右 / 上下 / 前後，cm）+ 深度計（手到鏡頭的距離）
#   左下：夾爪三爪（C 拇指 / A 食指 / B 中指）的根部 / 末節彎曲度 + 平行 <-> 對稱
#   右上：俯視小地圖（工作空間、桌面、籃子、物體、末端）+ 高度計
#   上方：後端 / 連線 / fps / 分數；中央：校正指示、回原位蓄力環、提示
#
# 兩種模式（左上角的按鈕或按 P 切換）：
#   遊玩模式：只留玩的時候需要的東西（手的骨架、預設位置圓圈、手臂狀態、分數、提示）
#   專業模式：上面全部的數據，畫面右邊多一欄參數面板，用滑鼠按 − / ＋ 調整
# 按鈕是畫在圖上的：draw() 每次重建 self.buttons，滑鼠點下去用 hit(x, y) 查是哪一個
# ============================================================

import math
import os
from collections import OrderedDict

import cv2
import numpy as np

from gesture_logic import LEFT_CAMERA, LEFT_CLUTCH
from hand_geometry import HAND_CONNECTIONS, focal_px

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:          # 沒有 Pillow 就退回 OpenCV 英文字
    Image = None


def _hex(h):
    """'#RRGGBB' -> OpenCV 的 BGR"""
    h = h.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


# ---- 莫蘭迪色系（跟 mm_class 同一組）----
IVORY = _hex("#EDE6DA")       # 一般文字
STONE = _hex("#A9A39A")       # 次要文字 / 未啟用
SAGE = _hex("#A7B59C")        # 手臂 / 離合
ROSE = _hex("#C9A39E")        # 夾爪
MIST = _hex("#94A9B8")        # 視角 / 深度
SAND = _hex("#D8C4A2")        # 分數 / 物體
BASKET = _hex("#9A7148")      # 小地圖上的籃子（跟 Isaac 裡的籃子同色）
MAUVE = _hex("#B3A1B5")       # 回原位 / 校正
CLAY = _hex("#C08A84")        # 警告
BUSY_TEXT = "另一個手勢程式在控制 Isaac：請關掉舊的那個"
BLUE = _hex("#5AA9E6")        # 左手的預設位置圓圈
BG = _hex("#3B3836")          # 面板底色
BTN = _hex("#5C5651")         # 按鈕
BTN_ON = _hex("#7D8F74")      # 選中的按鈕
SHADE = _hex("#2A2725")       # 文字描邊

# (封包裡的手指通道, 手指, 實際控制的夾爪)：食指 = B 爪、中指 = A 爪（mm_gripper_isaac_control.py 的 MY_JAW_JOINTS）
JAW_LABELS = (("C", "拇指", "C 爪"), ("A", "食指", "B 爪"), ("B", "中指", "A 爪"))

_FONT_DIR = "/usr/share/fonts/opentype/noto"
# 相機畫面的背景很花（人、燈、家具），細字看不清楚：內文用 Medium、標題用 Bold，整體再放大 TEXT_SCALE 倍
FONT_LIGHT = (os.path.join(_FONT_DIR, "NotoSansCJK-Medium.ttc"), 3)      # ttc 索引 3 = 繁體中文
FONT_REGULAR = (os.path.join(_FONT_DIR, "NotoSansCJK-Bold.ttc"), 3)
TEXT_SCALE = 1.05
PANEL_ALPHA = 0.78            # 面板底色的不透明度（原本 0.55，亮的背景會透上來）
SIDE_W = 380                  # 專業模式右邊參數欄的寬度（畫面高 720 時的像素）
_FALLBACKS = [
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 3),
    ("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", 3),
    ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 0),
    ("C:/Windows/Fonts/msjh.ttc", 0),                       # Windows：微軟正黑體
    ("C:/Windows/Fonts/NotoSansTC-VF.ttf", 0),
]


class TextRenderer:
    """把文字渲染成 BGRA 小圖快取起來，之後只做 alpha 貼圖（每幀重新用 PIL 畫整張圖太慢）"""

    def __init__(self, font_path=None, cache_size=1000):
        self._fonts, self._cache, self._cache_size, self._paths = {}, OrderedDict(), cache_size, {}
        if Image is not None:
            for weight, (path, idx) in (("light", FONT_LIGHT), ("regular", FONT_REGULAR)):
                cands = [(font_path, 3)] if font_path else [(path, idx)] + _FALLBACKS
                for p, i in cands:
                    if p and os.path.isfile(p):
                        self._paths[weight] = (p, i)
                        break
        self.cjk = bool(self._paths)
        if not self.cjk:
            print("[HUD] 找不到中文字型（或沒裝 Pillow），文字改用英文 / 問號顯示")

    def _font(self, size, weight):
        key = (size, weight)
        if key not in self._fonts:
            path, idx = self._paths.get(weight) or next(iter(self._paths.values()))
            self._fonts[key] = ImageFont.truetype(path, size, index=idx)
        return self._fonts[key]

    def _render(self, text, size, color, weight):
        key = (text, size, color, weight)
        patch = self._cache.get(key)
        if patch is not None:
            self._cache.move_to_end(key)
            return patch
        font = self._font(size, weight)
        l, t, r, b = font.getbbox(text)
        pad = 3
        img = Image.new("RGBA", (max(r - l, 1) + 2 * pad, max(b - t, 1) + 2 * pad), (0, 0, 0, 0))
        ImageDraw.Draw(img).text((pad - l, pad - t), text, font=font,
                                 fill=(color[2], color[1], color[0], 255),
                                 stroke_width=max(2, size // 9),
                                 stroke_fill=(SHADE[2], SHADE[1], SHADE[0], 255))
        patch = np.array(img)[:, :, [2, 1, 0, 3]]
        self._cache[key] = patch
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return patch

    def size(self, text, size, weight="light"):
        size = max(int(size * TEXT_SCALE), 10)
        return self._size_px(text, size, weight)

    def _size_px(self, text, size, weight):
        if not self.cjk:
            (w, h), _ = cv2.getTextSize(_ascii(text), cv2.FONT_HERSHEY_SIMPLEX, size / 32.0, 1)
            return w, h
        p = self._render(text, size, IVORY, weight)
        return p.shape[1], p.shape[0]

    def put(self, img, text, org, size=20, color=IVORY, anchor="lt", weight="light"):
        """anchor：第一個字元 l/c/r 水平、第二個 t/m/b 垂直"""
        size = max(int(size * TEXT_SCALE), 10)
        tw, th = self._size_px(text, size, weight)
        x, y = int(org[0]), int(org[1])
        x -= {"l": 0, "c": tw // 2, "r": tw}[anchor[0]]
        y -= {"t": 0, "m": th // 2, "b": th}[anchor[1]]
        if not self.cjk:
            cv2.putText(img, _ascii(text), (x, y + th), cv2.FONT_HERSHEY_SIMPLEX, size / 32.0, SHADE, 3, cv2.LINE_AA)
            cv2.putText(img, _ascii(text), (x, y + th), cv2.FONT_HERSHEY_SIMPLEX, size / 32.0, color, 1, cv2.LINE_AA)
            return
        _blit(img, self._render(text, size, color, weight), x, y)


# 物體的中文名稱（同 isaac_dashboard.OBJECT_NAMES；Isaac 端的 Python 不 import 這個檔案）
OBJECT_NAMES = {"cube": "方塊", "cylinder": "圓柱", "bar": "長條"}


def result_text(result):
    """一局的結果畫面文字：(標題, [主要的一行, 補充], 星星)。一個禮物一顆星"""
    score, total = int(result.get("score", 0)), int(result.get("total", 0)) or 3
    all_in = result.get("reason") == "all"
    title = "全部完成！" if all_in else "時間到！"
    extra = (f"只用了 {float(result.get('time_used', 0)):.1f} 秒" if all_in else
             "再快一點就能全部夾完！" if score else "多練習幾次就會了！")
    return title, [f"放進籃子 {score} / {total} 個禮物", extra], "★" * score + "☆" * max(total - score, 0)


def _ascii(text):
    return text.encode("ascii", "replace").decode()


def _blit(img, patch, x, y):
    H, W = img.shape[:2]
    ph, pw = patch.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + pw, W), min(y + ph, H)
    if x0 >= x1 or y0 >= y1:
        return
    p = patch[y0 - y:y1 - y, x0 - x:x1 - x]
    a = p[:, :, 3:4].astype(np.float32) / 255.0
    roi = img[y0:y1, x0:x1]
    roi[:] = (p[:, :, :3] * a + roi * (1.0 - a)).astype(np.uint8)


def _pt(p):
    return int(round(p[0])), int(round(p[1]))


def _arrow_tri(center, direction, size):
    d = np.asarray(direction, dtype=float)
    n = np.array([-d[1], d[0]])
    c = np.asarray(center, dtype=float)
    pts = [c + d * size, c - d * size * 0.6 + n * size * 0.75, c - d * size * 0.6 - n * size * 0.75]
    return np.array([_pt(p) for p in pts], dtype=np.int32)


class Hud:
    def __init__(self, mapper_cfg, font_path=None):
        self.cfg = mapper_cfg
        self.text = TextRenderer(font_path)
        self.buttons = []               # [(x0, y0, x1, y1, action)]：這一幀畫出來的按鈕
        self.hide_home_zones = False    # 手把模式：不用叫人把手放進圓圈

    def hit(self, x, y):
        """滑鼠點在哪個按鈕上；沒點到回傳 None"""
        for x0, y0, x1, y1, action in self.buttons:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return action
        return None

    def _button(self, img, rect, label, action, s, on=False, enabled=True, size=15):
        x0, y0, x1, y1 = rect
        cv2.rectangle(img, (x0, y0), (x1, y1), BTN_ON if on else BTN, -1, cv2.LINE_AA)
        cv2.rectangle(img, (x0, y0), (x1, y1), IVORY if on else STONE, max(1, int(1.5 * s)), cv2.LINE_AA)
        self.text.put(img, label, ((x0 + x1) // 2, (y0 + y1) // 2), size * s, IVORY if enabled else STONE, "cm",
                      weight="regular")
        if enabled:
            self.buttons.append((x0, y0, x1, y1, action))

    # ------------------------------------------------------------------
    def draw(self, frame, mapper, out, info):
        """畫在 frame 上；專業模式回傳加了右邊參數欄的新畫面（左邊相機畫面的座標不變）"""
        h, w = frame.shape[:2]
        s = h / 720.0
        telem = info.get("telem")
        pro = info.get("mode", "pro") == "pro"
        self.buttons = []

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, int(46 * s)), BG, -1)
        cv2.rectangle(overlay, (0, h - int(36 * s)), (w, h), BG, -1)
        rects = [self._clutch_rect(w, h, s, pro)]
        if pro:
            rects += [self._grip_rect(w, h, s), self._arm_rect(w, h, s)]
        for rect in rects:
            cv2.rectangle(overlay, rect[:2], rect[2:], BG, -1)
        if telem and pro:
            x0, y0, x1, y1 = self._minimap_rect(w, h, s)
            cv2.rectangle(overlay, (x0 - int(10 * s), y0 - int(28 * s)), (x1 + int(50 * s), y1 + int(44 * s)), BG, -1)
        cv2.addWeighted(overlay, PANEL_ALPHA, frame, 1.0 - PANEL_ALPHA, 0, dst=frame)

        r, l = mapper.right, mapper.left
        if info.get("calib") or info.get("stage") == "calib":
            self._draw_calib_zone(frame, mapper, info.get("calib"), w, h, s)
        elif info.get("stage") not in ("ready", "result"):        # 等開始 / 結果：手臂不動，不用叫人把手放進圓圈
            self._draw_home_zones(frame, mapper, w, h, s)
        if l.landmarks is not None:
            col = SAGE if l.mode == LEFT_CLUTCH else (MIST if l.mode == LEFT_CAMERA else STONE)
            self._draw_skeleton(frame, l.landmarks, col, s)
        if r.landmarks is not None:
            self._draw_skeleton(frame, r.landmarks, SAGE if out.clutch else IVORY, s)
            if info.get("calib") or info.get("stage") == "calib":
                pass                                        # 校正中手臂不動，不畫搖桿（只看校正的圓圈）
            elif self.cfg.arm_mode == "rate":
                self._draw_arm_stick(frame, mapper, out, w, h, s)
            elif pro:
                self._draw_right_marker(frame, mapper, out, w, h, s)
        self._draw_camera_stick(frame, mapper, s)
        self._draw_clutch(frame, mapper, out, w, h, s, pro)
        if pro:
            self._draw_grip(frame, mapper, out, info, w, h, s)
            self._draw_arm(frame, mapper, out, info, w, h, s)
        self._draw_top_bar(frame, info, w, h, s, pro)
        self._draw_bottom_bar(frame, info, w, h, s, pro)
        if telem and pro:
            self._draw_minimap(frame, telem, self._minimap_rect(w, h, s), s)
        self._draw_center_messages(frame, out, info, w, h, s)
        if out.rude:
            self._draw_rude(frame, w, h, s)
        if not pro:
            return frame
        side = int(SIDE_W * s)
        canvas = np.empty((h, w + side, 3), np.uint8)
        canvas[:, :w] = frame
        canvas[:, w:] = BG
        self._draw_params(canvas, info, w, side, h, s)
        return canvas

    # ---- 參數面板（專業模式，畫面右邊多出來的一欄）------------------------
    def _draw_params(self, img, info, x0, side, h, s):
        pad = int(18 * s)
        cv2.line(img, (x0, 0), (x0, h), SHADE, max(1, int(2 * s)))
        self.text.put(img, "專業模式", (x0 + pad, int(24 * s)), 22 * s, IVORY, "lm", weight="regular")
        pages = info.get("pages") or (("params", "參數"),)
        page = info.get("page", "params")
        tab_w = (side - 2 * pad) // len(pages)
        for i, (name, label) in enumerate(pages):
            tx = x0 + pad + i * tab_w
            self._button(img, (tx, int(42 * s), tx + tab_w - int(6 * s), int(72 * s)), label, ("page", name), s,
                         on=name == page, size=15)
        if page == "dance":
            self._draw_dance_page(img, info, x0, side, h, s)
            return
        rows = info.get("params") or []
        bw, bh = int(46 * s), int(30 * s)
        y = int(84 * s)
        avail = (h - y - int(70 * s)) / max(len(rows), 1)
        if avail < 60 * s:
            # 列數多、兩行放不下（標題會跟按鈕疊在一起）：改成一行，標題在左（括號裡的說明省略）、− 數值 ＋ 在右
            y = self._draw_param_rows_compact(img, rows, x0 + pad, x0 + side - pad, y, avail, s)
        for key, label, value, enabled, default in rows if avail >= 60 * s else ():
            # 跟預設值不一樣：標題變色，右邊寫預設值（存檔裡的舊值會一直蓋掉程式的預設值，要看得出來）
            self.text.put(img, label, (x0 + pad, y + int(12 * s)), 15 * s,
                          (SAND if default else IVORY) if enabled else STONE, "lm")
            if default:
                self.text.put(img, f"預設 {default}", (x0 + side - pad, y + int(12 * s)), 12 * s, STONE, "rm")
            by = y + int(26 * s)
            self._button(img, (x0 + pad, by, x0 + pad + bw, by + bh), "−", ("param", key, -1), s, enabled=enabled, size=20)
            self._button(img, (x0 + side - pad - bw, by, x0 + side - pad, by + bh), "＋", ("param", key, 1), s,
                         enabled=enabled, size=20)
            self.text.put(img, value, (x0 + side // 2, by + bh // 2), 20 * s, SAND if enabled else STONE, "cm",
                          weight="regular")
            y += int(min(64 * s, avail))
        y += int(6 * s)
        self._button(img, (x0 + pad, y, x0 + side - pad, y + bh), "全部恢復預設值", ("reset",), s)
        if not info.get("isaac_ok"):
            self.text.put(img, "Isaac 還沒連線：灰色的要連線後才能調", (x0 + pad, y + bh + int(22 * s)), 12 * s, CLAY, "lm")
        else:
            self.text.put(img, "用滑鼠按 − / ＋，自動存檔；黃色標題 = 改過（跟預設不同）", (x0 + pad, y + bh + int(22 * s)),
                          12 * s, STONE, "lm")

    def _draw_param_rows_compact(self, img, rows, x, right, y, avail, s):
        """參數一列一行：標題（改過 = 黃色）在左，− 數值 ＋ 在右。回傳畫完之後的 y"""
        row_h = int(min(44 * s, avail))
        bw, bh, val_w = int(34 * s), int(min(28 * s, row_h - 4)), int(96 * s)
        for key, label, value, enabled, default in rows:
            cy = y + row_h // 2
            self.text.put(img, label.split("（")[0], (x, cy), 14 * s, (SAND if default else IVORY) if enabled else STONE,
                          "lm")
            plus_x0 = right - bw
            minus_x0 = plus_x0 - val_w - bw
            self._button(img, (minus_x0, cy - bh // 2, minus_x0 + bw, cy + bh // 2), "−", ("param", key, -1), s,
                         enabled=enabled, size=18)
            self._button(img, (plus_x0, cy - bh // 2, right, cy + bh // 2), "＋", ("param", key, 1), s,
                         enabled=enabled, size=18)
            self.text.put(img, value.split("（")[0], (minus_x0 + bw + val_w // 2, cy), 16 * s, SAND if enabled else STONE, "cm",
                          weight="regular")
            y += row_h
        return y

    def _draw_dance_page(self, img, info, x0, side, h, s):
        """手臂跳舞頁：一局結束時表演什麼（跳舞 / 寫字）、試跳 / 試寫，看目前跳到哪一段、寫到哪個字"""
        pad = int(18 * s)
        view = info.get("dance") or {"state": "off", "moves": ()}
        state = view["state"]
        x, right = x0 + pad, x0 + side - pad
        self.text.put(img, "一局結束（結果畫面）時手臂會表演；試跳時手勢不會控制手臂", (x, int(92 * s)), 12 * s, STONE, "lm")
        y = int(108 * s)
        bw, bh = int(46 * s), int(30 * s)
        for key, label, value, enabled, default in info.get("dance_rows") or []:
            self.text.put(img, label, (x, y + int(12 * s)), 15 * s, IVORY if enabled else STONE, "lm")
            by = y + int(26 * s)
            self._button(img, (x, by, x + bw, by + bh), "−", ("param", key, -1), s, enabled=enabled, size=20)
            self._button(img, (right - bw, by, right, by + bh), "＋", ("param", key, 1), s, enabled=enabled, size=20)
            self.text.put(img, value, ((x + right) // 2, by + bh // 2), 17 * s, SAND if enabled else STONE, "cm",
                          weight="regular")
            y += int(66 * s)
        writing = view.get("style") == "write"
        status = {"off": "Isaac 還沒連線", "idle": "停住",
                  "test": "試寫字中" if writing else "試跳舞中",
                  "round": "寫字中（一局結束）" if writing else "跳舞中（一局結束）"}[state]
        self.text.put(img, status, (x, y + int(14 * s)), 22 * s, SAND if state in ("test", "round") else IVORY, "lm",
                      weight="regular")
        y += int(36 * s)
        if writing:
            text, letter, done = view.get("text") or "", view.get("letter"), view.get("done")
            cell = (right - x) // max(len(text), 1)
            for i, ch in enumerate(text):
                cx = x + cell * i + cell // 2
                lit = done or (letter is not None and i <= letter)
                self.text.put(img, ch, (cx, y + int(22 * s)), 30 * s, SAND if lit else STONE, "cm", weight="regular")
                if not done and letter == i:
                    cv2.rectangle(img, (cx - cell // 2 + 4, y + int(44 * s)), (cx + cell // 2 - 4, y + int(48 * s)), SAND, -1)
            y += int(60 * s)
            line = "寫完了，筆跡慢慢消失" if done else (f"寫第 {letter + 1} 個字「{text[letter]}」"
                                                      if letter is not None and text else "移到寫字的位置")
            self.text.put(img, line, (x, y), 14 * s, IVORY, "lm")
            y += int(14 * s)
            cv2.rectangle(img, (x, y), (right, y + int(6 * s)), STONE, 1)
            cv2.rectangle(img, (x, y), (x + int((right - x) * view.get("progress", 0.0)), y + int(6 * s)), IVORY, -1)
        elif view.get("move") is not None:
            for i, (name, hint) in enumerate(view.get("moves") or ()):
                on = view["move"] == i
                bh2 = int(62 * s)
                cv2.rectangle(img, (x, y), (right, y + bh2), SAND if on else STONE, max(1, int((2 if on else 1) * s)),
                              cv2.LINE_AA)
                self.text.put(img, f"{i + 1}. {name}", (x + int(12 * s), y + int(16 * s)), 16 * s,
                              SAND if on else IVORY, "lm", weight="regular")
                self.text.put(img, hint, (x + int(12 * s), y + int(38 * s)), 12 * s, STONE, "lm")
                if on:
                    frac = min(view["move_t"] / view["move_sec"], 1.0)
                    cv2.rectangle(img, (x + int(12 * s), y + int(50 * s)),
                                  (x + int(12 * s) + int((right - x - int(24 * s)) * frac), y + int(55 * s)), SAND, -1)
                y += bh2 + int(8 * s)
            self.text.put(img, f"這一輪 {view['loop_t']:.1f} / {view['loop_sec']:.0f} 秒", (x, y + int(10 * s)), 14 * s,
                          IVORY, "lm")
        else:
            for title, hint in (("跳舞", "搖擺拍手 → 畫 8 字，16 秒一輪"),
                                ("寫字", "寫 Miis Lab / CLAWSMAS，寫完筆跡慢慢消失")):
                self.text.put(img, title, (x, y + int(12 * s)), 16 * s, IVORY, "lm", weight="regular")
                self.text.put(img, hint, (x, y + int(32 * s)), 12 * s, STONE, "lm")
                y += int(50 * s)
        bh = int(36 * s)
        by = h - int(96 * s)
        if state == "test":
            self._button(img, (x, by, right, by + bh), "停止，回原位", ("dance", "stop"), s, size=16)
        else:
            mid = (x + right) // 2
            self._button(img, (x, by, mid - int(5 * s), by + bh), "試跳舞", ("dance", "start"), s, on=True,
                         enabled=state != "off", size=16)
            self._button(img, (mid + int(5 * s), by, right, by + bh), "試寫字", ("dance", "write"), s, on=True,
                         enabled=state != "off", size=16)
        note = {"round": "一局結束的表演：下一位開始時會停", "off": "Isaac 連線後才能試"}.get(
            state, "寫完 / 換成跳舞 / 停止時，筆跡會慢慢消失")
        self.text.put(img, note, (x, by + bh + int(22 * s)), 12 * s, CLAY if state == "off" else STONE, "lm")

    # ------------------------------------------------------------------
    def _draw_skeleton(self, img, lm, color, s):
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, _pt(lm[a]), _pt(lm[b]), color, max(1, int(2 * s)), cv2.LINE_AA)
        for i, p in enumerate(lm):
            c = ROSE if i in (4, 8, 12) else IVORY       # 控制夾爪的三個指尖
            cv2.circle(img, _pt(p), max(2, int((5 if i in (4, 8, 12) else 3) * s)), c, -1, cv2.LINE_AA)

    def _draw_home_zones(self, img, mapper, w, h, s):
        """還沒回到預設位置的手：畫出要放回去的圓圈（右手一定畫；左手在畫面裡才畫，單手操作時不用管它）"""
        if not self.cfg.home_zone or self.hide_home_zones:
            return
        r, l = mapper.right, mapper.left
        for side, show, palm, label, col, dwell in (
                ("right", not r.ready, r.palm_px if r.present else None, "右手放這裡", SAND, r.dwell),
                ("left", l.present and not l.ready, l.palm, "左手放這裡", BLUE, l.dwell)):
            if not show:
                continue
            center, radius = mapper.home_px(side, w, h)
            if dwell > 0:                                    # 手在圓圈裡：停一下，外圈跑滿就開始
                cv2.ellipse(img, _pt(center), (int(radius + 10 * s), int(radius + 10 * s)), -90, 0, 360 * dwell,
                            col, max(4, int(8 * s)), cv2.LINE_AA)
            cv2.circle(img, _pt(center), int(radius), SHADE, max(4, int(7 * s)), cv2.LINE_AA)     # 深色外框，亮背景也看得到
            cv2.circle(img, _pt(center), int(radius), col, max(2, int(4 * s)), cv2.LINE_AA)
            cv2.drawMarker(img, _pt(center), col, cv2.MARKER_CROSS, int(22 * s), max(2, int(3 * s)), cv2.LINE_AA)
            self.text.put(img, label, (center[0], center[1] - radius - 20 * s), 22 * s, col, "cm", weight="regular")
            if palm is not None and dwell <= 0:              # 手在畫面裡、還沒到圓圈：畫一條線指過去
                cv2.arrowedLine(img, _pt(palm), _pt(center), col, max(2, int(3 * s)), cv2.LINE_AA, tipLength=0.08)

    def _draw_calib_zone(self, img, mapper, calib, w, h, s):
        """校正：右手放進右邊的圓圈（跟教學 / 遊戲同一個位置）。圓圈上方寫這一步要擺的手勢，
        手在圓圈裡外圈就開始跑，跑滿 = 這一步量完；下方即時回饋手勢對不對、還剩幾秒。calib = None：還沒按 K"""
        center, radius = mapper.home_px("right", w, h)
        c, R = _pt(center), int(radius)
        r = mapper.right
        waiting = calib is None or calib.get("waiting", True)
        col = SAND if waiting else SAGE
        if not waiting:
            ring = int(R + 12 * s)
            cv2.circle(img, c, ring, SHADE, max(6, int(11 * s)), cv2.LINE_AA)
            cv2.ellipse(img, c, (ring, ring), -90, 0, 360 * float(np.clip(calib.get("step_progress", 0), 0, 1)),
                        SAGE, max(5, int(9 * s)), cv2.LINE_AA)
        cv2.circle(img, c, R, SHADE, max(4, int(7 * s)), cv2.LINE_AA)
        cv2.circle(img, c, R, col, max(2, int(4 * s)), cv2.LINE_AA)
        if calib is None:
            title, pose = "右手放這裡", "open"
        else:
            step = calib["progress"][0]
            pose = calib.get("pose", "open")
            title = f"{step + 1} / {calib.get('total', 2)}　{calib.get('pose_text', calib.get('instruction', ''))}"
        self._tag(img, title, (c[0], c[1] - R - int(40 * s)), 30 * s, col)
        if calib is None:
            status, status_col = "按 K 開始校正", IVORY
        elif waiting:
            status, status_col = "把右手放進圓圈就開始", IVORY
        elif calib.get("pose_ok") is False:
            status = "手指再張開一點" if pose == "open" else "再握緊一點（大拇指包住）"
            status_col = CLAY
        else:
            status, status_col = f"很好，保持不動　{max(0, math.ceil(calib.get('remaining', 0)))}", SAGE
        y = c[1] + R + int(38 * s)
        self._tag(img, status, (c[0], y), 24 * s, status_col)
        if calib and calib.get("warning"):
            self._tag(img, calib["warning"], (c[0], y + int(42 * s)), 20 * s, CLAY)
        if waiting and r.present and r.palm_px is not None \
                and np.linalg.norm(np.asarray(r.palm_px) - center) > radius:      # 手在畫面裡、還沒進圓圈：指過去
            cv2.arrowedLine(img, _pt(r.palm_px), c, col, max(2, int(3 * s)), cv2.LINE_AA, tipLength=0.08)
        elif waiting:
            cv2.drawMarker(img, c, col, cv2.MARKER_CROSS, int(22 * s), max(2, int(3 * s)), cv2.LINE_AA)

    def _tag(self, img, text, center, size, col):
        """畫面上的字加一塊半透明深色底（亮的背景、紅字也看得清楚）；不會超出畫面左右"""
        tw, th = self.text.size(text, size, "regular")
        pad = max(4, int(size * 0.4))
        cx = int(np.clip(center[0], tw / 2 + pad, img.shape[1] - tw / 2 - pad))
        x0, y0 = max(cx - tw // 2 - pad, 0), max(int(center[1] - th / 2 - pad * 0.6), 0)
        x1, y1 = min(cx + tw // 2 + pad, img.shape[1]), min(int(center[1] + th / 2 + pad * 0.6), img.shape[0])
        if x1 > x0 and y1 > y0:
            roi = img[y0:y1, x0:x1]
            roi[:] = (roi * 0.25 + np.array(SHADE) * 0.75).astype(img.dtype)
        self.text.put(img, text, (cx, center[1]), size, col, "cm", weight="regular")

    def _draw_right_marker(self, img, mapper, out, w, h, s):
        """手掌中心 + 深度圈；離合時畫起點與連線"""
        r = mapper.right
        if r.palm_px is None:
            return
        col = SAGE if out.clutch else STONE
        rad = max(int(r.palm_size * 0.55), 8)
        cv2.circle(img, _pt(r.palm_px), rad, col, max(1, int(2 * s)), cv2.LINE_AA)
        cv2.circle(img, _pt(r.palm_px), max(3, int(5 * s)), col, -1, cv2.LINE_AA)
        if out.clutch and mapper.anchor is not None:
            f = focal_px(w, self.cfg.hfov_deg)
            a = mapper.anchor
            ap = np.array([a[0] * f / a[2] + w / 2, a[1] * f / a[2] + h / 2])
            cv2.line(img, _pt(ap), _pt(r.palm_px), SAGE, max(1, int(2 * s)), cv2.LINE_AA)
            cv2.drawMarker(img, _pt(ap), STONE, cv2.MARKER_CROSS, int(18 * s), max(1, int(2 * s)), cv2.LINE_AA)
            # 起點那一刻的手掌大小（虛線感：細圈）對照現在的大小 = 前後推了多少
            a_rad = max(int(f * self.cfg.palm_m / a[2] * 0.55), 8)
            cv2.circle(img, _pt(ap), a_rad, STONE, 1, cv2.LINE_AA)

    def _draw_arm_stick(self, img, mapper, out, w, h, s):
        """搖桿模式：起點的死區圈 + 外圈，手掌連一條線過去；離中心越遠手臂越快
        外圈畫成跟左手視角搖桿一樣大（cam_radius），只是記號：實際推到底的距離還是 rate_full_m，
        通常比外圈遠（手離鏡頭 0.6 m 時約 1.7 倍）。死區圈照 rate_deadzone_m / rate_full_m 的比例縮"""
        r = mapper.right
        if not out.clutch or mapper.anchor is None or r.palm_px is None:
            return
        f = focal_px(w, self.cfg.hfov_deg)
        a = mapper.anchor
        k = f / a[2]                                        # 起點那個距離上，1 m = 幾像素
        c = np.array([a[0] * k + w / 2, a[1] * k + h / 2])
        full = int(self.cfg.cam_radius * h)
        dead = int(full * self.cfg.rate_deadzone_m / max(self.cfg.rate_full_m, 1e-6))
        moving = bool(np.any(np.abs(out.arm_vel) > 1e-6))
        cv2.circle(img, _pt(c), full, SHADE, max(3, int(5 * s)), cv2.LINE_AA)
        cv2.circle(img, _pt(c), full, SAGE, max(1, int(2 * s)), cv2.LINE_AA)
        cv2.circle(img, _pt(c), dead, IVORY, max(1, int(2 * s)), cv2.LINE_AA)
        cv2.drawMarker(img, _pt(c), IVORY, cv2.MARKER_CROSS, int(16 * s), max(1, int(2 * s)), cv2.LINE_AA)
        cv2.line(img, _pt(c), _pt(r.palm_px), SAGE if moving else STONE, max(2, int(4 * s)), cv2.LINE_AA)
        cv2.circle(img, _pt(r.palm_px), int(12 * s), SAGE if moving else STONE, -1, cv2.LINE_AA)
        # 前後：手比起點近 / 遠，在手掌旁邊標出來（手掌大小推的深度，看不出來的話靠這個）
        fwd = out.arm_vel[2]
        if abs(fwd) > 1e-6:
            self.text.put(img, "往前" if fwd > 0 else "往後", (r.palm_px[0], r.palm_px[1] + 34 * s), 16 * s, SAGE, "cm",
                          weight="regular")
        if not moving:
            self.text.put(img, "停", (c[0], c[1] - dead - 16 * s), 15 * s, IVORY, "cm")

    def _draw_camera_stick(self, img, mapper, s):
        l = mapper.left
        if l.mode != LEFT_CAMERA or l.center is None:
            return
        R = int(self.cfg.cam_radius * img.shape[0])
        c = l.center
        cv2.circle(img, _pt(c), R, MIST, max(1, int(2 * s)), cv2.LINE_AA)
        cv2.circle(img, _pt(c), int(R * self.cfg.cam_deadzone), STONE, 1, cv2.LINE_AA)
        knob = c + np.array([l.raw[0], -l.raw[1]]) * R
        cv2.line(img, _pt(c), _pt(knob), MIST, max(2, int(3 * s)), cv2.LINE_AA)
        cv2.circle(img, _pt(knob), int(14 * s), MIST, -1, cv2.LINE_AA)
        for label, d in (("放大", (0, -1)), ("縮小", (0, 1)), ("左繞", (-1, 0)), ("右繞", (1, 0))):
            self.text.put(img, label, c + np.array(d) * (R + 22 * s), 16 * s, IVORY, "cm")

    # ---- 離合 ----------------------------------------------------------
    def _clutch_rect(self, w, h, s, pro=True):
        return int(12 * s), int(58 * s), int(400 * s), int((176 if pro else 148) * s)

    def _draw_clutch(self, img, mapper, out, w, h, s, pro=True):
        x0, y0, x1, y1 = self._clutch_rect(w, h, s, pro)
        l = mapper.left
        one_hand = self.cfg.clutch_mode == "one_hand"
        zone = self.cfg.home_zone
        if out.clutch and one_hand and self.cfg.arm_mode == "rate":
            title, col, sub = "手臂跟著右手（搖桿）", SAGE, "手離中心越遠移得越快，回到中間就停"
        elif out.clutch and one_hand:
            title, col, sub = "手臂跟著右手", SAGE, ("右手移出畫面 = 停住，放回圓圈重新開始" if zone else
                                                  "右手移出畫面 = 停住，放回來重新開始")
        elif one_hand and not (l.present and l.mode == LEFT_CAMERA):
            title, col, sub = "手臂停住", STONE, ("把右手放到右邊的圓圈，手臂就會跟著動" if zone else
                                                "把右手放進畫面，手臂就會跟著動")
        elif out.clutch:
            title, col, sub = "手臂跟隨中", SAGE, "左手張開 = 停住（可以把右手移回中間）"
        elif out.waiting_right:
            title, col, sub = "左手握著，找不到右手", CLAY, "右手放進畫面"
        elif l.present and l.mode == LEFT_CAMERA:
            title, col, sub = "調整視角", MIST, "左右 = 環繞　上下 = 放大縮小"
        else:
            title, col, sub = "手臂停住", STONE, "左手握拳 = 開始跟隨　比食指 = 轉視角"
        cv2.circle(img, (x0 + int(26 * s), y0 + int(30 * s)), int(13 * s), col, -1 if out.clutch else max(1, int(2 * s)),
                   cv2.LINE_AA)
        self.text.put(img, title, (x0 + int(50 * s), y0 + int(30 * s)), 22 * s, col, "lm", weight="regular")
        self.text.put(img, sub, (x0 + int(14 * s), y0 + int(66 * s)), 15 * s, IVORY, "lm")
        lock = "夾爪鎖定中 (G)" if mapper.grip_locked else ""
        if pro:
            state = "左手 " + ({"clutch": "握拳", "camera": "食指", "idle": "張開"}[l.mode] if l.present else "不在畫面")
            lock = state + ("　" + lock if lock else "")
        if lock:
            self.text.put(img, lock, (x0 + int(14 * s), y1 - int(18 * s)), 14 * s,
                          CLAY if mapper.grip_locked else STONE, "lm")

    # ---- 夾爪 ----------------------------------------------------------
    def _grip_rect(self, w, h, s):
        return int(12 * s), h - int(250 * s), int(340 * s), h - int(46 * s)

    def _draw_grip(self, img, mapper, out, info, w, h, s):
        x0, y0, x1, y1 = self._grip_rect(w, h, s)
        r = mapper.right
        telem = info.get("telem") or {}
        meas = telem.get("grip_meas") or {}
        title = "夾爪 · 握拳 = 夾" if self.cfg.grip_mode == "simple" else "夾爪"
        self.text.put(img, title, (x0 + int(14 * s), y0 + int(18 * s)), 18 * s, ROSE, "lm", weight="regular")
        if self.cfg.grip_mode != "simple":
            self.text.put(img, "每指：根部 | 末節", (x1 - int(12 * s), y0 + int(18 * s)), 13 * s, STONE, "rm")
        bar_h = int(96 * s)
        base_y = y0 + int(46 * s) + bar_h
        col_w = (x1 - x0 - int(28 * s)) / 3
        for k, (jaw, finger, jaw_name) in enumerate(JAW_LABELS):
            cx = x0 + int(14 * s) + col_w * (k + 0.5)
            g = r.grip.get(jaw, np.zeros(2))
            for b, (val, bw_off) in enumerate(((g[0], -1), (g[1], 1))):
                bx = int(cx + bw_off * 12 * s)
                bw = int(9 * s)
                cv2.rectangle(img, (bx - bw, base_y - bar_h), (bx + bw, base_y), STONE, 1, cv2.LINE_AA)
                fill = int(np.clip(val, 0, 1) * bar_h)
                if fill > 0:
                    cv2.rectangle(img, (bx - bw + 2, base_y - fill), (bx + bw - 2, base_y - 1),
                                  ROSE if b == 0 else _hex("#D9B8B3"), -1)
            if jaw in meas:                                   # 夾爪實際根部彎曲（Isaac 回傳）：小三角
                my = base_y - int(np.clip(meas[jaw], 0, 1) * bar_h)
                cv2.fillPoly(img, [_arrow_tri((cx - 30 * s, my), (1, 0), 6 * s)], IVORY, cv2.LINE_AA)
            self.text.put(img, finger, (cx, base_y + int(18 * s)), 16 * s, IVORY, "cm")
            self.text.put(img, jaw_name, (cx, base_y + int(42 * s)), 13 * s, STONE, "cm")

    # ---- 手臂位移 / 深度 -------------------------------------------------
    def _arm_rect(self, w, h, s):
        return w - int(392 * s), h - int(218 * s), w - int(12 * s), h - int(46 * s)

    def _draw_arm(self, img, mapper, out, info, w, h, s):
        x0, y0, x1, y1 = self._arm_rect(w, h, s)
        r = mapper.right
        col = SAGE if out.clutch else STONE
        rate = self.cfg.arm_mode == "rate"
        self.text.put(img, "手臂速度" if rate else "手臂位移", (x0 + int(14 * s), y0 + int(18 * s)), 18 * s, col, "lm",
                      weight="regular")
        if rate:
            note = f"最快 {self.cfg.rate_speed * 100:.0f} cm/s"
        else:
            gx_, gz_ = self.cfg.gain_xy, self.cfg.gain_depth
            note = "倍率 " + (f"×{gx_:.2f}" if abs(gx_ - gz_) < 1e-6 else f"×{gx_:.2f} / ×{gz_:.2f}") + " (- / =)"
        self.text.put(img, note, (x1 - int(60 * s), y0 + int(18 * s)), 13 * s, IVORY, "rm")
        rng = self.cfg.rate_speed if rate else 0.30          # 長條滿格 = 最快速度 / ±30 cm
        vals = out.arm_vel if rate else out.hand
        unit = "cm/s" if rate else "cm"
        bx0, bx1 = x0 + int(70 * s), x1 - int(140 * s)
        bc = (bx0 + bx1) // 2
        for i, (name, v) in enumerate((("左右", vals[0]), ("上下", vals[1]), ("前後", vals[2]))):
            y = y0 + int((54 + 34 * i) * s)
            self.text.put(img, name, (x0 + int(14 * s), y), 15 * s, IVORY, "lm")
            cv2.line(img, (bx0, y), (bx1, y), STONE, 1, cv2.LINE_AA)
            cv2.line(img, (bc, y - int(6 * s)), (bc, y + int(6 * s)), STONE, 1, cv2.LINE_AA)
            vx = int(bc + np.clip(v / rng, -1, 1) * (bx1 - bc))
            if out.clutch:
                cv2.line(img, (bc, y), (vx, y), SAGE, max(3, int(6 * s)), cv2.LINE_AA)
            self.text.put(img, f"{v * 100:+.0f} {unit}", (bx1 + int(10 * s), y), 14 * s, IVORY if out.clutch else STONE,
                          "lm")
        # 深度計：手到鏡頭的距離
        gx = x1 - int(34 * s)
        gy0, gy1 = y0 + int(42 * s), y1 - int(26 * s)
        cv2.line(img, (gx, gy0), (gx, gy1), STONE, max(1, int(2 * s)), cv2.LINE_AA)
        zmin, zmax = 0.2, 1.2

        def zy(z):
            return int(np.clip(gy1 - (z - zmin) / (zmax - zmin) * (gy1 - gy0), gy0, gy1))

        if mapper.anchor is not None and out.clutch:
            cv2.line(img, (gx - int(8 * s), zy(mapper.anchor[2])), (gx + int(8 * s), zy(mapper.anchor[2])), STONE, 1)
        if r.pos_cam is not None and r.present:
            cv2.fillPoly(img, [_arrow_tri((gx - 10 * s, zy(r.pos_cam[2])), (1, 0), 7 * s)], MIST, cv2.LINE_AA)
            self.text.put(img, f"手離鏡頭 {r.pos_cam[2]:.2f} m", (gx - int(22 * s), y1 - int(14 * s)), 13 * s, MIST, "rm")
        self.text.put(img, "近", (gx + int(10 * s), gy1), 12 * s, STONE, "lm")
        self.text.put(img, "遠", (gx + int(10 * s), gy0), 12 * s, STONE, "lm")

    # ---- 狀態列 ---------------------------------------------------------
    def _draw_top_bar(self, img, info, w, h, s, pro=True):
        y = int(23 * s)
        # 模式切換：兩格按鈕，亮的那一格是目前的模式
        x, bw, by0, by1 = int(12 * s), int(78 * s), int(7 * s), int(39 * s)
        self._button(img, (x, by0, x + bw, by1), "遊玩", ("mode", "play"), s, on=not pro)
        self._button(img, (x + bw, by0, x + 2 * bw, by1), "專業", ("mode", "pro"), s, on=pro)
        x += 2 * bw + int(18 * s)
        if pro:
            backend = info.get("backend", "")
            self.text.put(img, backend, (x, y), 16 * s, MAUVE, "lm", weight="regular")
            x += self.text.size(backend, int(16 * s), "regular")[0] + int(22 * s)
            ok = info.get("isaac_ok")
            cv2.circle(img, (x, y), max(3, int(5 * s)), SAGE if ok else CLAY, -1, cv2.LINE_AA)
            link = "Isaac 已連線" if ok else "等待 Isaac Sim"
            self.text.put(img, link, (x + int(12 * s), y), 18 * s, SAGE if ok else CLAY, "lm")
            x += int(12 * s) + self.text.size(link, int(18 * s))[0] + int(18 * s)
            self.text.put(img, f"{info.get('fps', 0):.0f} fps", (x, y), 16 * s, STONE, "lm")
            x += int(90 * s)
        if info.get("rec") is not None:
            secs = int(info["rec"])
            cv2.circle(img, (x, y), max(4, int(7 * s)), _hex("#D9534F"), -1, cv2.LINE_AA)
            self.text.put(img, f"錄影 {secs // 60}:{secs % 60:02d}（V 停止）", (x + int(14 * s), y), 16 * s, CLAY, "lm",
                          weight="regular")
        game = ((info.get("telem") or {}).get("game")) or {}
        if game.get("state") in ("playing", "finished", "practice"):
            if game["state"] == "practice":
                clock, col = "練習", STONE
            else:
                left = int(np.ceil(max(float(game.get("time_left", 0.0)), 0.0)))
                clock, col = f"剩 {left // 60}:{left % 60:02d}", CLAY if left <= 10 else IVORY
            self.text.put(img, clock, (w - int(18 * s), y), 22 * s, col, "rm", weight="regular")
            total = game.get("total")
            self.text.put(img, f"分數  {game.get('score', 0)}" + (f" / {total}" if total else ""),
                          (w - int(130 * s), y), 22 * s, SAND, "rm", weight="regular")
            if game.get("held"):
                self.text.put(img, f"夾著 {game['held']}", (w - int(280 * s), y), 16 * s, ROSE, "rm")

    def _draw_bottom_bar(self, img, info, w, h, s, pro=True):
        y = h - int(18 * s)
        if pro:
            hint = ("空白鍵 暫停　H 回原位　B 雙手回預設　C 視角　R 重來　O 張開　G 鎖夾爪　K 校正　V 錄影　T 教學　"
                    "J 手把　S 問卷　M 鏡像　F 全螢幕　−/＋ 倍率　P 模式　Q 離開")
        else:
            hint = "H 回原位　B 雙手回預設　R 重來　O 張開夾爪　T 教學　空白鍵 暫停　J 手把　S 問卷　P 專業模式　Q 離開"
        self.text.put(img, hint, (int(16 * s), y), 14 * s, IVORY, "lm")
        telem = info.get("telem")
        if telem and pro:
            tcp = telem.get("tcp", [0, 0, 0])
            edge = any(telem.get("limit", [False] * 3))
            txt = ("到達邊界  " if edge else "末端 ") + f"{tcp[0]:.2f}, {tcp[1]:.2f}, {tcp[2]:.2f} m"
            self.text.put(img, txt, (w - int(16 * s), y - int(22 * s)), 14 * s,   # 快捷鍵那行很長：放在上面一行
                          CLAY if edge else STONE, "rm")

    # ---- 小地圖 ---------------------------------------------------------
    def _minimap_rect(self, w, h, s):
        size = int(150 * s)
        x1 = w - int(66 * s)
        y0 = int(84 * s)
        return x1 - size, y0, x1, y0 + size

    def _draw_minimap(self, img, telem, rect, s):
        """俯視圖：上 = 往前（遠離遊戲相機）、右 = 往右，跟著視角轉"""
        x0, y0, x1, y1 = rect
        yaw = math.radians(telem.get("yaw_deg", 0.0))
        fwd = np.array([math.cos(yaw), math.sin(yaw)])
        right = np.array([math.sin(yaw), -math.cos(yaw)])
        wmin = np.asarray(telem.get("ws_min", [0.25, -0.45, 0.1]), dtype=float)
        wmax = np.asarray(telem.get("ws_max", [0.75, 0.45, 0.7]), dtype=float)
        ctr = (wmin[:2] + wmax[:2]) / 2
        span = float(np.linalg.norm(wmax[:2] - wmin[:2])) * 1.25
        size = x1 - x0

        def to_px(p):
            q = np.asarray(p[:2], dtype=float) - ctr
            u = np.array([q @ right, q @ fwd]) / span
            return int(x0 + (0.5 + u[0]) * size), int(y0 + (0.5 - u[1]) * size)

        def poly(lo, hi, color, thick=1, fill=False):
            pts = [to_px((a, b)) for a, b in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))]
            arr = np.array(pts, np.int32)
            if fill:
                cv2.fillPoly(img, [arr], color, cv2.LINE_AA)
            else:
                cv2.polylines(img, [arr], True, color, thick, cv2.LINE_AA)

        self.text.put(img, "俯視", (x0, y0 - int(6 * s)), 14 * s, STONE, "lb")
        poly(wmin, wmax, STONE)
        game = telem.get("game") or {}
        if game.get("table"):
            t = game["table"]
            poly(t[0], t[1], _hex("#55504B"), fill=True)
        if game.get("goal"):
            gx, gy, gh = game["goal"]
            rgb = game.get("goal_color")
            basket_color = tuple(int(v * 255) for v in reversed(rgb)) if rgb else BASKET
            poly((gx - gh, gy - gh), (gx + gh, gy + gh), basket_color, max(2, int(3 * s)))
        bx, by = to_px((0.0, 0.0))
        if x0 <= bx <= x1 and y0 <= by <= y1:
            cv2.circle(img, (bx, by), max(3, int(5 * s)), STONE, 1, cv2.LINE_AA)
        cam_c = ((x0 + x1) // 2, y1 + int(12 * s))
        cv2.fillPoly(img, [_arrow_tri(cam_c, (0, -1), 7 * s)], MIST, cv2.LINE_AA)
        for ob in game.get("objects") or []:
            rgb = ob.get("color")
            col = (int(rgb[2] * 255), int(rgb[1] * 255), int(rgb[0] * 255)) if rgb else SAND   # 跟 Isaac 裡的顏色一樣
            cv2.circle(img, to_px(ob["pos"]), max(3, int(6 * s)), col, -1, cv2.LINE_AA)
            if ob.get("name") == game.get("held"):
                cv2.circle(img, to_px(ob["pos"]), max(5, int(9 * s)), IVORY, max(1, int(2 * s)), cv2.LINE_AA)
        if telem.get("target") is not None:
            cv2.circle(img, to_px(telem["target"]), max(4, int(7 * s)), SAGE, 1, cv2.LINE_AA)
        tcp = telem.get("tcp")
        if tcp is not None:
            cv2.circle(img, to_px(tcp), max(3, int(5 * s)), IVORY, -1, cv2.LINE_AA)

        gx = x1 + int(26 * s)
        cv2.line(img, (gx, y0), (gx, y1), STONE, max(1, int(2 * s)), cv2.LINE_AA)
        zlo, zhi = 0.0, wmax[2]

        def z_px(z):
            return int(np.clip(y1 - (z - zlo) / max(zhi - zlo, 1e-6) * (y1 - y0), y0, y1))

        if game.get("table_z") is not None:
            cv2.line(img, (gx - int(8 * s), z_px(game["table_z"])), (gx + int(8 * s), z_px(game["table_z"])),
                     _hex("#55504B"), max(2, int(4 * s)))
        if tcp is not None:
            cv2.fillPoly(img, [_arrow_tri((gx - 11 * s, z_px(tcp[2])), (1, 0), 7 * s)], IVORY, cv2.LINE_AA)
        self.text.put(img, "高度", (gx, y0 - int(6 * s)), 14 * s, STONE, "cb")
        cam = telem.get("cam") or {}
        if cam:
            self.text.put(img, f"視角 {cam.get('azim', 0):.0f}° · {cam.get('dist', 0):.1f} m",
                          ((x0 + x1) // 2 + int(20 * s), y1 + int(34 * s)), 14 * s, STONE, "cm")

    # ---- 中央訊息 -------------------------------------------------------
    def _draw_tutorial(self, img, tut, w, h, s, pro):
        """新手教學：第幾步 + 要做什麼 + 小提示。放在畫面下方（專業模式在左下 / 右下兩個框中間）；
        放不下（4:3 畫面）就放在左下框上面、右手圓圈的左邊，不要蓋住右手要放的圓圈"""
        bw, bh = int(520 * s), int(96 * s)
        lo, hi = (int(340 * s), w - int(392 * s)) if pro else (0, w)
        y1 = h - int(46 * s)
        if hi - lo >= bw + int(16 * s):
            x0 = (lo + hi) // 2 - bw // 2
        else:
            ring_left = int(self.cfg.home_right[0] * w - self.cfg.home_radius * h)
            x0, y1 = int(12 * s), h - int(260 * s)
            bw = max(min(bw, ring_left - x0 - int(24 * s)), int(300 * s))
        cx, y0 = x0 + bw // 2, y1 - bh
        overlay = img.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + bw, y1), BG, -1)
        cv2.addWeighted(overlay, 0.85, img, 0.15, 0, dst=img)
        col = SAGE if tut["done"] else SAND
        cv2.rectangle(img, (x0, y0), (x0 + bw, y1), col, max(1, int(2 * s)), cv2.LINE_AA)
        pad = int(16 * s)
        self.text.put(img, f"新手教學 {tut['index']} / {tut['total']}", (x0 + pad, y0 + int(20 * s)), 15 * s, col, "lm",
                      weight="regular")
        for k in range(tut["total"]):                      # 進度點
            done = k < tut["index"] - 1 or tut["done"]
            cv2.circle(img, (x0 + bw - pad - int((tut["total"] - 1 - k) * 18 * s), y0 + int(20 * s)), max(3, int(5 * s)),
                       col if done or k == tut["index"] - 1 else STONE, -1 if done else max(1, int(2 * s)), cv2.LINE_AA)
        self.text.put(img, tut["title"], (cx, y0 + int(52 * s)), 26 * s, IVORY, "cm", weight="regular")
        self.text.put(img, tut["hint"], (cx, y0 + int(80 * s)), 15 * s, STONE, "cm")
        if not tut["done"]:                                # 跳過按鈕：貼在教學框右上角外面（滑鼠點 / 按 T）
            gap, bh2, bw2 = int(6 * s), int(32 * s), int(150 * s)
            self._button(img, (x0 + bw - bw2, y0 - gap - bh2, x0 + bw, y0 - gap), "跳過教學（T）",
                         ("tutorial", "skip"), s)

    def _draw_too_far(self, img, w, h, s, pro, minimap):
        """手在畫面上太小：上方中間，遊玩 / 專業 / 教學 / 校正都顯示（手不見了之後還會多留幾秒）。
        畫面窄（640×480）時往右讓開左上的離合框（和專業模式右上的小地圖），還是放不下就放到離合框下面"""
        bw, bh = int(440 * s), int(64 * s)
        cx0, cy0, cx1, cy1 = self._clutch_rect(w, h, s, pro)
        right = (self._minimap_rect(w, h, s)[0] - int(20 * s)) if minimap else w - int(12 * s)
        x0, y0 = max(w // 2 - bw // 2, cx1 + int(12 * s)), cy0 - int(2 * s)
        if x0 + bw > right:                    # 跟離合框一樣寬、貼在它下面（不會蓋到右手的圓圈）
            x0, y0, bw = cx0, cy1 + int(8 * s), cx1 - cx0
        overlay = img.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + bw, y0 + bh), BG, -1)
        cv2.addWeighted(overlay, 0.85, img, 0.15, 0, dst=img)
        cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), CLAY, max(1, int(2 * s)), cv2.LINE_AA)
        cx = x0 + bw // 2
        self.text.put(img, "手離鏡頭太遠，靠近一點", (cx, y0 + int(22 * s)), 22 * s, CLAY, "cm", weight="regular")
        self.text.put(img, "手在畫面上太小，快要抓不到了", (cx, y0 + int(48 * s)), 14 * s, IVORY, "cm")

    def _draw_rude(self, img, w, h, s):
        """比中指：相機畫面正中間，蓋在所有提示上面"""
        bw, bh = int(560 * s), int(96 * s)
        x0, y0 = w // 2 - bw // 2, h // 2 - bh // 2
        overlay = img.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + bw, y0 + bh), BG, -1)
        cv2.addWeighted(overlay, 0.92, img, 0.08, 0, dst=img)
        cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), CLAY, max(2, int(3 * s)), cv2.LINE_AA)
        self.text.put(img, "請勿對著螢幕比中指", (w // 2, h // 2), 36 * s, CLAY, "cm", weight="regular")

    def _draw_intro(self, img, title, lines, buttons, w, h, s):
        """開場流程的提示框（畫面中間）：標題 + 說明 + 一排按鈕 [(文字, action), ...]，第一個是主要按鈕"""
        bw, pad = int(480 * s), int(18 * s)
        bh = int((70 + 26 * len(lines) + 56) * s)
        x0, y0 = w // 2 - bw // 2, h // 2 - bh // 2
        overlay = img.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + bw, y0 + bh), BG, -1)
        cv2.addWeighted(overlay, 0.88, img, 0.12, 0, dst=img)
        cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), SAND, max(1, int(2 * s)), cv2.LINE_AA)
        cx = w // 2
        self.text.put(img, title, (cx, y0 + int(36 * s)), 28 * s, SAND, "cm", weight="regular")
        for k, line in enumerate(lines):
            self.text.put(img, line, (cx, y0 + int((72 + 26 * k) * s)), 16 * s, IVORY, "cm")
        bh2, gap = int(36 * s), int(12 * s)
        widths = [int(190 * s) if k == 0 else int(130 * s) for k in range(len(buttons))]
        bx, by = cx - (sum(widths) + gap * (len(buttons) - 1)) // 2, y0 + bh - pad - bh2
        for k, ((label, action), bw2) in enumerate(zip(buttons, widths)):
            self._button(img, (bx, by, bx + bw2, by + bh2), label, action, s, on=k == 0, size=17 if k == 0 else 15)
            bx += bw2 + gap

    def _draw_center_messages(self, img, out, info, w, h, s):
        c = (w // 2, h // 2)
        if out.too_far:
            pro = info.get("mode", "pro") == "pro"
            self._draw_too_far(img, w, h, s, pro, pro and bool(info.get("telem")))
        calib = info.get("calib")
        stage = info.get("stage")
        if stage == "calib" and calib is None:
            self._draw_intro(img, "開始前：校正手部",
                             ["右手放進右邊的圓圈，跟著指示張開、握拳，大約 7 秒"],
                             [("按 K 開始校正", ("calib", "start")), ("跳過校正", ("calib", "skip"))], w, h, s)
            self._draw_status(img, info, c, s)
            return
        if stage == "ready":
            self._draw_intro(img, "準備好了！",
                             ["一局 2 分鐘：把桌上的禮物全部夾進籃子", "想再看一次教學可以按 T"],
                             [("按空白鍵開始遊戲", ("game", "start"))], w, h, s)
            self._draw_status(img, info, c, s)
            return
        if stage == "result":
            title, lines, stars = result_text(info.get("result") or {})
            self._draw_intro(img, f"{title}　{stars}", lines,
                             [("重新開始（換下一位）", ("game", "next"))], w, h, s)
            self._draw_status(img, info, c, s)
            return
        if calib is not None:
            # 圓圈、進度、手勢回饋畫在右手的圓圈上（_draw_calib_zone）；這裡只有說明和跳過鈕
            self.text.put(img, calib["instruction"], (c[0], h - int(150 * s)), 24 * s, IVORY, "cm", weight="regular")
            bw2, bh2 = int(150 * s), int(32 * s)                  # 跳過：用原本的校正（沒校正過 = 預設值）
            by = h - int(122 * s)
            self._button(img, (c[0] - bw2 // 2, by, c[0] + bw2 // 2, by + bh2), "跳過校正（K）", ("calib", "skip"), s)
            return
        telem = info.get("telem") or {}
        grab = None
        if telem.get("attached") or (telem.get("game") or {}).get("held"):      # held = 沒靠輔助、真的用手指夾起來
            grab = ("夾住了！張開手就放下", SAGE)
        elif telem.get("assist_block"):
            grab = ("沒夾好：手張開再夾一次", CLAY)
        elif telem.get("grab_ready"):
            grab = ("可以夾了：握拳！", SAND)
        elif telem.get("grab_above"):
            grab = ("再往下一點，套住物體才能夾", IVORY)
        tut = info.get("tutorial")
        if tut:
            self._draw_tutorial(img, tut, w, h, s, info.get("mode", "pro") == "pro")
        elif grab:                                         # 教學中不另外顯示（教學那一行已經在講同一件事）
            self.text.put(img, grab[0], (c[0], h - int(280 * s)), 26 * s, grab[1], "cm", weight="regular")
        elif telem.get("slow", 1.0) < 0.9:
            self.text.put(img, "靠近物體：手臂放慢", (c[0], h - int(280 * s)), 20 * s, STONE, "cm")

        self._draw_status(img, info, c, s)

    def _draw_status(self, img, info, c, s):
        """暫停 / 相機錯誤 / 等 Isaac / 一般通知，和得分閃字（在左上離合框下方）"""
        msg = None
        if info.get("paused"):
            msg, col = "暫停中　按空白鍵繼續", MAUVE
        elif info.get("camera_error"):
            msg, col = info["camera_error"], CLAY
        elif info.get("busy"):
            msg, col = BUSY_TEXT, CLAY
        elif not info.get("isaac_ok"):
            msg, col = "等待 Isaac Sim 端啟動 mm_gripper_isaac_control.py", CLAY
        elif info.get("notice"):
            msg, col = info["notice"], MAUVE
        if msg:
            self.text.put(img, msg, (c[0], int(206 * s)), 24 * s, col, "cm", weight="regular")
        if info.get("flash"):
            self.text.put(img, info["flash"], (c[0], int(250 * s)), 28 * s, SAND, "cm", weight="regular")
