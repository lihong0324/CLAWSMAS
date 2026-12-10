# ============================================================
# 相機畫面上的遊戲 HUD（OpenCV 畫圖形 + PIL 畫中文字）
#
# 視覺風格：簡約字型（Noto Sans TC DemiLight / Regular）+ 莫蘭迪色系（低彩度、帶灰的柔和色）
#   右側：手臂搖桿（握拳 = 前後左右 / 食指 = 升降，下方兩個模式標籤顯示目前是哪一種）
#   左側：視角搖桿（左右 = 環繞、上下 = 放大縮小）
#   右上：俯視小地圖（上 = 往前 = 遠離鏡頭，跟著視角轉）+ 高度計
#   上方：連線狀態 / 分數 / 倒數；中央：回原位蓄力環、暫停 / 遊戲結束提示
# ============================================================

import math
import os
from collections import OrderedDict

import cv2
import numpy as np

from gesture_logic import MODE_HORIZONTAL, MODE_VERTICAL
from hand_tracker import HAND_CONNECTIONS

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:          # 沒有 Pillow 就退回 OpenCV 英文字
    Image = None


def _hex(h):
    """'#RRGGBB' -> OpenCV 的 BGR"""
    h = h.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


# ---- 莫蘭迪色系 ----
IVORY = _hex("#EDE6DA")       # 一般文字
STONE = _hex("#A9A39A")       # 次要文字 / 未啟用
SAGE = _hex("#A7B59C")        # 手臂：水平移動
ROSE = _hex("#C9A39E")        # 手臂：升降
MIST = _hex("#94A9B8")        # 視角
SAND = _hex("#D8C4A2")        # 分數 / 金幣
MAUVE = _hex("#B3A1B5")       # 回原位 / 提示
CLAY = _hex("#C08A84")        # 警告（低彩度的紅）
BG = _hex("#3B3836")          # 面板底色（暖灰）
SHADE = _hex("#2A2725")       # 文字描邊 / 陰影

ARM_COLORS = {MODE_HORIZONTAL: SAGE, MODE_VERTICAL: ROSE}

_FONT_DIR = "/usr/share/fonts/opentype/noto"
# (檔名, ttc 索引)；NotoSansCJK 的 ttc 依序是 JP / KR / SC / TC / HK，3 = 繁體中文
FONT_LIGHT = (os.path.join(_FONT_DIR, "NotoSansCJK-DemiLight.ttc"), 3)
FONT_REGULAR = (os.path.join(_FONT_DIR, "NotoSansCJK-Regular.ttc"), 3)
_FALLBACKS = [
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 3),
    ("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", 3),
    ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 0),
    ("C:/Windows/Fonts/msjh.ttc", 0),                       # Windows：微軟正黑體
    ("C:/Windows/Fonts/NotoSansTC-VF.ttf", 0),
]

_EN = {"前": "FWD", "後": "BACK", "左": "L", "右": "R", "上升": "UP", "下降": "DOWN",
       "放大": "ZOOM+", "縮小": "ZOOM-", "左繞": "<", "右繞": ">"}


class TextRenderer:
    """把文字渲染成 BGRA 小圖快取起來，之後只做 alpha 貼圖（每幀重新用 PIL 畫整張圖太慢）"""

    def __init__(self, font_path=None, cache_size=800):
        self._fonts = {}
        self._cache = OrderedDict()
        self._cache_size = cache_size
        self._paths = {}
        if Image is not None:
            for weight, (path, idx) in (("light", FONT_LIGHT), ("regular", FONT_REGULAR)):
                cands = [(font_path, 3)] if font_path else [(path, idx)] + _FALLBACKS
                for p, i in cands:
                    if p and os.path.isfile(p):
                        self._paths[weight] = (p, i)
                        break
        self.cjk = bool(self._paths)
        if not self.cjk:
            print("[HUD] 找不到中文字型（或沒裝 Pillow），文字改用英文顯示")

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
                                 stroke_width=max(1, size // 16),
                                 stroke_fill=(SHADE[2], SHADE[1], SHADE[0], 200))
        patch = np.array(img)[:, :, [2, 1, 0, 3]]          # RGBA -> BGRA
        self._cache[key] = patch
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return patch

    def size(self, text, size, weight="light"):
        if not self.cjk:
            (w, h), _ = cv2.getTextSize(_ascii(text), cv2.FONT_HERSHEY_SIMPLEX, size / 32.0, 1)
            return w, h
        p = self._render(text, size, IVORY, weight)
        return p.shape[1], p.shape[0]

    def put(self, img, text, org, size=20, color=IVORY, anchor="lt", weight="light"):
        """anchor：第一個字元 l/c/r 水平、第二個 t/m/b 垂直，例如 "cm" = 以 org 為中心"""
        tw, th = self.size(text, size, weight)
        x, y = int(org[0]), int(org[1])
        x -= {"l": 0, "c": tw // 2, "r": tw}[anchor[0]]
        y -= {"t": 0, "m": th // 2, "b": th}[anchor[1]]
        if not self.cjk:
            cv2.putText(img, _ascii(text), (x, y + th), cv2.FONT_HERSHEY_SIMPLEX, size / 32.0, SHADE, 3, cv2.LINE_AA)
            cv2.putText(img, _ascii(text), (x, y + th), cv2.FONT_HERSHEY_SIMPLEX, size / 32.0, color, 1, cv2.LINE_AA)
            return
        _blit(img, self._render(text, size, color, weight), x, y)


def _ascii(text):
    for zh, en in _EN.items():
        text = text.replace(zh, en)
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
    """以 center 為中心、指向 direction 的實心三角形頂點"""
    d = np.asarray(direction, dtype=float)
    n = np.array([-d[1], d[0]])
    c = np.asarray(center, dtype=float)
    pts = [c + d * size, c - d * size * 0.6 + n * size * 0.75, c - d * size * 0.6 - n * size * 0.75]
    return np.array([_pt(p) for p in pts], dtype=np.int32)


def _lerp_color(a, b, t):
    t = float(np.clip(t, 0.0, 1.0))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


class Hud:
    def __init__(self, mapper_cfg, font_path=None):
        self.cfg = mapper_cfg
        self.text = TextRenderer(font_path)

    # ------------------------------------------------------------------
    def draw(self, frame, mapper, out, info):
        """frame：鏡像後的 BGR 畫面（直接畫在上面）；info：狀態 dict（見 gesture_controller.py）"""
        h, w = frame.shape[:2]
        s = h / 720.0                                     # 以 720p 為基準等比縮放所有尺寸
        self._home_text = mapper.home_gesture_text()
        telem = info.get("telem")

        # 半透明底色先畫在 overlay 上，最後一次混合
        overlay = frame.copy()
        for side in ("right", "left"):
            c, r = self._geom(mapper, side, w, h)
            cv2.circle(overlay, _pt(c), int(r * 1.38), BG, -1, cv2.LINE_AA)
        cv2.rectangle(overlay, (0, 0), (w, int(46 * s)), BG, -1)
        cv2.rectangle(overlay, (0, h - int(32 * s)), (w, h), BG, -1)
        mm_rect = self._minimap_rect(w, h, s)
        if telem:
            x0, y0, x1, y1 = mm_rect
            cv2.rectangle(overlay, (x0 - int(10 * s), y0 - int(28 * s)),
                          (x1 + int(50 * s), y1 + int(44 * s)), BG, -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, dst=frame)

        for side in ("right", "left"):
            st = getattr(mapper, side)
            if st.landmarks is not None:
                self._draw_skeleton(frame, st.landmarks, self._side_color(st, side) if st.engaged else STONE, s)

        self._draw_arm_stick(frame, mapper, w, h, s)
        self._draw_camera_stick(frame, mapper, w, h, s)
        self._draw_top_bar(frame, out, info, w, h, s)
        self._draw_bottom_bar(frame, info, w, h, s)
        if telem:
            self._draw_minimap(frame, telem, mm_rect, s)
        self._draw_center_messages(frame, out, info, w, h, s)
        return frame

    # ------------------------------------------------------------------
    def _geom(self, mapper, side, w, h):
        st = getattr(mapper, side)
        cfg = mapper.stick_cfg(side)
        center = st.center if st.center is not None else np.array([cfg.center[0] * w, cfg.center[1] * h])
        return center, cfg.radius * h

    @staticmethod
    def _side_color(st, side):
        return ARM_COLORS.get(st.mode, SAGE) if side == "right" else MIST

    def _draw_skeleton(self, img, lm, color, s):
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, _pt(lm[a]), _pt(lm[b]), color, max(1, int(2 * s)), cv2.LINE_AA)
        for p in lm:
            cv2.circle(img, _pt(p), max(2, int(3 * s)), IVORY, -1, cv2.LINE_AA)

    def _ring(self, img, c, R, color, s, active):
        cv2.circle(img, _pt(c), R, color if active else STONE, max(1, int((3 if active else 2) * s)), cv2.LINE_AA)

    def _knob(self, img, st, center, r, color, s):
        """knob（被限制在圓內）+ 手掌實際位置的小點"""
        if not st.present:
            return
        if st.engaged:
            knob = center + np.array([st.raw[0], -st.raw[1]]) * r
            cv2.line(img, _pt(center), _pt(knob), color, max(2, int(3 * s)), cv2.LINE_AA)
            cv2.circle(img, _pt(knob), int(22 * s), color, -1, cv2.LINE_AA)
            cv2.circle(img, _pt(knob), int(22 * s), IVORY, max(1, int(2 * s)), cv2.LINE_AA)
        else:
            cv2.circle(img, _pt(center), int(22 * s), STONE, max(1, int(2 * s)), cv2.LINE_AA)
        if st.palm is not None:
            cv2.circle(img, _pt(st.palm), max(3, int(5 * s)), color if st.engaged else STONE, -1, cv2.LINE_AA)

    def _dir_arrow(self, img, c, R, d, label, amount, color, s, dim=False):
        """圓外的方向箭頭 + 文字；amount (0~1) 越大越亮越大"""
        lit = amount > 0.02
        col = color if lit else (_lerp_color(STONE, SHADE, 0.45) if dim else STONE)
        tip = c + np.array(d) * R * 1.13
        cv2.fillPoly(img, [_arrow_tri(tip, d, 10 * s * (1.0 + 0.5 * amount))], col, cv2.LINE_AA)
        lab = c + np.array(d) * (R * 1.13 + 30 * s)
        self.text.put(img, label, lab, int(20 * s), color if lit else (STONE if dim else IVORY), "cm")

    # ---- 右手：手臂 ----------------------------------------------------
    def _draw_arm_stick(self, img, mapper, w, h, s):
        st = mapper.right
        c, r = self._geom(mapper, "right", w, h)
        R = int(r)
        mode = st.mode
        color = ARM_COLORS[mode]
        active = st.present and st.engaged
        self._ring(img, c, R, color, s, active)
        cv2.circle(img, _pt(c), int(R * mapper.cfg.arm.deadzone), STONE, 1, cv2.LINE_AA)

        vx, vy = st.value if active else (0.0, 0.0)
        horiz = not active or mode == MODE_HORIZONTAL
        if horiz:
            cv2.line(img, (int(c[0]) - R, int(c[1])), (int(c[0]) + R, int(c[1])), STONE, 1, cv2.LINE_AA)
            cv2.line(img, (int(c[0]), int(c[1]) - R), (int(c[0]), int(c[1]) + R), STONE, 1, cv2.LINE_AA)
            dirs = (("前", (0, -1), max(vy, 0)), ("後", (0, 1), max(-vy, 0)),
                    ("左", (-1, 0), max(-vx, 0)), ("右", (1, 0), max(vx, 0)))
            for label, d, amt in dirs:
                self._dir_arrow(img, c, R, d, label, amt, SAGE, s)
        else:
            bw = int(16 * s)
            cv2.rectangle(img, (int(c[0]) - bw, int(c[1]) - R + int(8 * s)),
                          (int(c[0]) + bw, int(c[1]) + R - int(8 * s)), STONE, 1, cv2.LINE_AA)
            fill_to = c[1] - st.raw[1] * (R - 8 * s)
            if abs(vy) > 0.02:
                cv2.rectangle(img, (int(c[0]) - bw + 3, int(min(c[1], fill_to))),
                              (int(c[0]) + bw - 3, int(max(c[1], fill_to))), ROSE, -1)
            for label, d, amt in (("上升", (0, -1), max(vy, 0)), ("下降", (0, 1), max(-vy, 0))):
                self._dir_arrow(img, c, R, d, label, amt, ROSE, s)
        self._knob(img, st, c, r, color, s)

        # 模式標籤：握拳 · 前後左右 / 食指 · 升降（目前的模式填色）
        chips = ((MODE_HORIZONTAL, "握拳 · 前後左右", SAGE), (MODE_VERTICAL, "食指 · 升降", ROSE))
        y = c[1] + R + int(110 * s)                       # 標題「右手 · 手臂」下方
        gap = int(8 * s)
        widths = [self.text.size(t, int(16 * s))[0] + int(20 * s) for _, t, _ in chips]
        x = c[0] - (sum(widths) + gap) / 2
        for (m, t, col), cw in zip(chips, widths):
            on = active and mode == m
            x0, y0, x1, y1 = int(x), int(y - 14 * s), int(x + cw), int(y + 14 * s)
            if on:
                cv2.rectangle(img, (x0, y0), (x1, y1), col, -1, cv2.LINE_AA)
            cv2.rectangle(img, (x0, y0), (x1, y1), col if on else STONE, 1, cv2.LINE_AA)
            self.text.put(img, t, ((x0 + x1) / 2, y), int(16 * s), SHADE if on else IVORY, "cm",
                          weight="regular" if on else "light")
            x += cw + gap

        self.text.put(img, "右手 · 手臂", (c[0], c[1] + R + int(76 * s)), int(20 * s), color if active else IVORY, "cm",
                      weight="regular")
        if not st.present:
            self.text.put(img, "右手放這裡", c, int(20 * s), IVORY, "cm")
        elif not st.engaged:
            self.text.put(img, "握拳 或 比食指", (c[0], c[1] - R * 0.42), int(16 * s), STONE, "cm")

    # ---- 左手：視角 ----------------------------------------------------
    def _draw_camera_stick(self, img, mapper, w, h, s):
        st = mapper.left
        c, r = self._geom(mapper, "left", w, h)
        R = int(r)
        active = st.present and st.engaged
        self._ring(img, c, R, MIST, s, active)
        cv2.circle(img, _pt(c), int(R * mapper.cfg.camera.deadzone), STONE, 1, cv2.LINE_AA)
        vx, vy = st.value if active else (0.0, 0.0)
        for label, d, amt in (("放大", (0, -1), max(vy, 0)), ("縮小", (0, 1), max(-vy, 0)),
                              ("左繞", (-1, 0), max(-vx, 0)), ("右繞", (1, 0), max(vx, 0))):
            self._dir_arrow(img, c, R, d, label, amt, MIST, s)
        self._knob(img, st, c, r, MIST, s)
        self.text.put(img, "左手 · 視角", (c[0], c[1] + R + int(76 * s)), int(20 * s), MIST if active else IVORY, "cm",
                      weight="regular")
        if not st.present:
            self.text.put(img, "左手放這裡", c, int(20 * s), IVORY, "cm")
        elif not st.engaged:
            self.text.put(img, "握拳開始轉動", (c[0], c[1] - R * 0.42), int(16 * s), STONE, "cm")

    # ---- 狀態列 ---------------------------------------------------------
    def _draw_top_bar(self, img, out, info, w, h, s):
        y = int(23 * s)
        self.text.put(img, "MM 手勢遙控", (int(16 * s), y), int(22 * s), IVORY, "lm", weight="regular")
        ok = info.get("isaac_ok")
        cv2.circle(img, (int(178 * s), y), max(3, int(5 * s)), SAGE if ok else CLAY, -1, cv2.LINE_AA)
        self.text.put(img, "Isaac 已連線" if ok else "等待 Isaac Sim", (int(190 * s), y), int(18 * s),
                      SAGE if ok else CLAY, "lm")
        self.text.put(img, f"{info.get('fps', 0):.0f} fps", (int(330 * s), y), int(16 * s), STONE, "lm")

        game = ((info.get("telem") or {}).get("game")) or {}
        if game.get("state") in ("ready", "playing", "over"):
            secs = int(max(game.get("time_left", 0.0), 0.0) + 0.999)   # 無條件進位，顯示 5:00 而不是 4:59
            col = CLAY if secs < 30 else IVORY
            self.text.put(img, f"{secs // 60}:{secs % 60:02d}", (w - int(18 * s), y), int(24 * s), col, "rm",
                          weight="regular")
            self.text.put(img, f"分數  {game.get('score', 0)}", (w - int(110 * s), y), int(22 * s), SAND, "rm",
                          weight="regular")

    def _draw_bottom_bar(self, img, info, w, h, s):
        y = h - int(16 * s)
        hint = "空白鍵 暫停    H 回原位    C 重設視角    R 重新開始    Q 離開"
        if self._home_text:
            hint += f"    ·    {self._home_text} {self.cfg.home_hold_sec:.1f} 秒 = 回原位"
        self.text.put(img, hint, (int(16 * s), y), int(15 * s), STONE, "lm")
        telem = info.get("telem")
        if telem:
            tcp = telem.get("tcp", [0, 0, 0])
            edge = any(telem.get("limit", [False] * 3))
            txt = f"末端 {tcp[0]:.2f}, {tcp[1]:.2f}, {tcp[2]:.2f} m" + ("    到達邊界" if edge else "")
            self.text.put(img, txt, (w - int(16 * s), y), int(15 * s), CLAY if edge else STONE, "rm")

    # ---- 小地圖 ---------------------------------------------------------
    def _minimap_rect(self, w, h, s):
        size = int(150 * s)
        x1 = w - int(66 * s)
        y0 = int(84 * s)
        return x1 - size, y0, x1, y0 + size

    def _draw_minimap(self, img, telem, rect, s):
        """俯視圖：上 = 往前（遠離鏡頭）、右 = 往右，跟著視角一起轉，跟操控手感一致"""
        x0, y0, x1, y1 = rect
        yaw = math.radians(telem.get("yaw_deg", 0.0))
        fwd = np.array([math.cos(yaw), math.sin(yaw)])
        right = np.array([math.sin(yaw), -math.cos(yaw)])
        wmin = np.asarray(telem.get("ws_min", [0.2, -0.5, 0.1]), dtype=float)
        wmax = np.asarray(telem.get("ws_max", [0.8, 0.5, 0.7]), dtype=float)
        corners = [np.array([a, b]) for a in (wmin[0], wmax[0]) for b in (wmin[1], wmax[1])]
        ctr = (wmin[:2] + wmax[:2]) / 2
        span = float(np.linalg.norm(wmax[:2] - wmin[:2])) * 1.25
        size = x1 - x0

        def to_px(p_world):
            q = np.asarray(p_world[:2], dtype=float) - ctr
            u = np.array([q @ right, q @ fwd]) / span
            return int(x0 + (0.5 + u[0]) * size), int(y0 + (0.5 - u[1]) * size)

        self.text.put(img, "俯視", (x0, y0 - int(6 * s)), int(14 * s), STONE, "lb")
        box = [to_px(c) for c in corners]
        cv2.polylines(img, [np.array([box[0], box[1], box[3], box[2]], np.int32)], True, STONE, 1, cv2.LINE_AA)
        bx, by = to_px((0.0, 0.0))
        if x0 <= bx <= x1 and y0 <= by <= y1:
            cv2.circle(img, (bx, by), max(3, int(5 * s)), STONE, 1, cv2.LINE_AA)
        # 鏡頭永遠在小地圖正下方（往前 = 遠離鏡頭）
        cam_c = ((x0 + x1) // 2, y1 + int(12 * s))
        cv2.fillPoly(img, [_arrow_tri(cam_c, (0, -1), 7 * s)], MIST, cv2.LINE_AA)

        game = telem.get("game") or {}
        coin = game.get("coin")
        if coin is not None:
            cv2.circle(img, to_px(coin), max(4, int(7 * s)), SAND, -1, cv2.LINE_AA)
        if telem.get("target") is not None:
            cv2.circle(img, to_px(telem["target"]), max(4, int(7 * s)), SAGE, 1, cv2.LINE_AA)
        tcp = telem.get("tcp")
        if tcp is not None:
            cv2.circle(img, to_px(tcp), max(3, int(5 * s)), IVORY, -1, cv2.LINE_AA)

        # 高度計
        gx = x1 + int(26 * s)
        cv2.line(img, (gx, y0), (gx, y1), STONE, max(1, int(2 * s)), cv2.LINE_AA)

        def z_px(z):
            return int(np.clip(y1 - (z - wmin[2]) / max(wmax[2] - wmin[2], 1e-6) * (y1 - y0), y0, y1))

        if coin is not None:
            cv2.circle(img, (gx, z_px(coin[2])), max(4, int(6 * s)), SAND, -1, cv2.LINE_AA)
        if tcp is not None:
            cv2.fillPoly(img, [_arrow_tri((gx - 11 * s, z_px(tcp[2])), (1, 0), 7 * s)], IVORY, cv2.LINE_AA)
        self.text.put(img, "高度", (gx, y0 - int(6 * s)), int(14 * s), STONE, "cb")

        cam = telem.get("cam") or {}
        info = f"視角 {cam.get('azim', 0):.0f}° · {cam.get('dist', 0):.1f} m" if cam else ""
        if coin is not None and tcp is not None and abs(coin[2] - tcp[2]) > 0.03:
            info = ("金幣在上方" if coin[2] > tcp[2] else "金幣在下方") + (f"    {info}" if info else "")
        if info:
            self.text.put(img, info, ((x0 + x1) // 2 + int(20 * s), y1 + int(34 * s)), int(14 * s), STONE, "cm")

    # ---- 中央訊息 -------------------------------------------------------
    def _draw_center_messages(self, img, out, info, w, h, s):
        c = (w // 2, h // 2)
        if out.home_progress > 0:
            R = int(54 * s)
            cv2.circle(img, c, R, STONE, max(1, int(2 * s)), cv2.LINE_AA)
            cv2.ellipse(img, c, (R, R), -90, 0, 360 * out.home_progress, MAUVE, max(3, int(6 * s)), cv2.LINE_AA)
            self.text.put(img, "回原位", c, int(22 * s), MAUVE, "cm", weight="regular")

        msg = None
        game = (info.get("telem") or {}).get("game") or {}
        if info.get("paused"):
            msg, col = "暫停中　按空白鍵繼續", MAUVE
        elif info.get("camera_error"):
            msg, col = info["camera_error"], CLAY
        elif not info.get("isaac_ok"):
            msg, col = "等待 Isaac Sim 端啟動 mm_isaac_arm_control.py", CLAY
        elif game.get("state") == "over":
            msg, col = f"時間到　得分 {game.get('score', 0)}　按 R 重新開始", SAND
        elif game.get("state") == "ready":
            msg, col = "移動手臂就開始計時　去收集金幣", IVORY
        if msg:
            self.text.put(img, msg, (c[0], int(78 * s)), int(24 * s), col, "cm")
        if info.get("flash"):
            self.text.put(img, info["flash"], (c[0], int(118 * s)), int(28 * s), SAND, "cm", weight="regular")
