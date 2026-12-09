# ============================================================
# 手臂寫字：用夾爪在空中寫出一串字（Miis Lab / CLAWSMAS），純邏輯（只用 numpy，不碰 Isaac Sim，可離線測試）
#
# 兩種字形（FONTS）：
#   script  草寫斜體（Miis Lab）：小寫字前後連筆，小寫字高 0.55
#   title   標題大寫字（CLAWSMAS）：粗體海報字的骨架，每個字一兩筆、字和字分開寫，只稍微往右斜
# 一個字由幾筆平滑曲線組成（控制點用 Catmull-Rom 連起來，尖角的地方分段）；
# 座標以「大寫字高 = 1」為單位：u 往右、v 往上，基線 v = 0。
# 排版後整串字左右置中，放在一個面向鏡頭的垂直平面上：u -> 世界 +y（畫面右邊）、v -> 世界 +z（上），平面在 x = plane_x。
# 寫字路徑：先往上抬、再移到第一筆的起點（不會掃到桌上的禮物），每一筆照筆順寫，筆和筆之間提筆移動（不留痕跡），
# 轉角（方向變超過 CORNER_DEG）停一下再轉，字比較清楚；每一段都是 smoothstep 加減速，最快 speed。
# 提筆移到下一筆的起點後先停 settle 秒再下筆（手臂還在晃就下筆，起筆會歪一點）。
# 寫完移到 rest（字的後上方，不擋字），mm_gripper_isaac_control.py 讓筆跡慢慢消失，停一下再重寫一次。
# ============================================================

from dataclasses import dataclass

import numpy as np

X_HEIGHT = 0.55
SLANT = 0.22            # 草寫斜體：往上每 1 往右 SLANT
TITLE_SLANT = 0.10      # 標題字只稍微斜一點（站得比較穩，但不會死板）
LINK_V = 0.15           # 連筆的高度：小寫字從這裡進來、從這裡出去，前後兩個字的筆畫接在一起
CORNER_DEG = 35.0
MIN_SEG_SEC = 0.25
_STEP = 0.01            # 曲線取樣間距（字高 = 1）
_SMOOTH_PASSES = 12     # 每一段曲線再磨平幾次（[1, 2, 1] / 4 濾波，兩端固定）：控制點的地方曲率不會突然變


def _catmull_rom(ctrl, step=_STEP):
    """通過所有控制點的平滑曲線（centripetal Catmull-Rom，不會打結 / 過衝）"""
    p = np.asarray(ctrl, dtype=float)
    if len(p) < 3:
        n = max(2, int(np.linalg.norm(p[-1] - p[0]) / step) + 1)
        return [tuple(p[0] + f * (p[-1] - p[0])) for f in np.linspace(0.0, 1.0, n)]
    ext = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = [tuple(p[0])]
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1:i + 3]
        t1 = np.linalg.norm(p1 - p0) ** 0.5
        t2 = t1 + np.linalg.norm(p2 - p1) ** 0.5
        t3 = t2 + np.linalg.norm(p3 - p2) ** 0.5
        n = max(2, int(np.linalg.norm(p2 - p1) / step) + 1)
        for t in np.linspace(t1, t2, n)[1:]:
            a1 = (t1 - t) / t1 * p0 + t / t1 * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / t2 * a1 + t / t2 * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append(tuple((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2))
    return out


def _smooth(pts, passes=_SMOOTH_PASSES, step=_STEP):
    """照弧長重新等距取樣，再用 [1, 2, 1] / 4 濾波磨幾次（兩端不動）：Catmull-Rom 在控制點的地方曲率會跳，磨過比較順"""
    p = np.asarray(pts, dtype=float)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    n = max(3, int(cum[-1] / step) + 1)
    s = np.linspace(0.0, cum[-1], n)
    p = np.column_stack([np.interp(s, cum, p[:, 0]), np.interp(s, cum, p[:, 1])])
    for _ in range(passes):
        p[1:-1] = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
    return [tuple(q) for q in p]


def _stroke(*runs, slant=SLANT):
    """一筆 = 幾段平滑曲線，段和段的接點是尖角（筆在那裡折回）；最後整筆斜體"""
    pts = []
    for run in runs:
        pts += _smooth(_catmull_rom(run))[1 if pts else 0:]
    return [(u + slant * v, v) for u, v in pts]


def _title(*runs):
    return _stroke(*runs, slant=TITLE_SLANT)


def _dot(cu, cv, r=0.045):
    a = np.radians(np.linspace(90.0, 450.0, 13))
    return [(cu + SLANT * cv + r * np.cos(t), cv + r * np.sin(t)) for t in a]


def _arc(cu, cv, ru, rv, deg0, deg1, n):
    """橢圓弧上的控制點（角度從 +u 逆時針量）"""
    return [(cu + ru * np.cos(t), cv + rv * np.sin(t)) for t in np.radians(np.linspace(deg0, deg1, n))]


H, L = X_HEIGHT, LINK_V

# 字 -> (字寬：下一個字往右移多少, [筆畫, ...])；草寫體，座標以「大寫字高 = 1」為單位：u 往右、v 往上，基線 v = 0。
# 連筆的字從 (0, LINK_V) 進來、從 (字寬, LINK_V) 出去，前後兩個字接成一條線；斜體前的座標，字形見 _stroke
GLYPHS = {
    # M：左上勾一下起筆、直下，再兩個拱，最後收到右邊連到下一個字
    "M": (1.10, [_stroke([(0.04, 0.78), (0.14, 0.94), (0.26, 1.0), (0.31, 0.92), (0.27, 0.5), (0.20, 0.0)],
                         [(0.20, 0.0), (0.30, 0.55), (0.45, 0.92), (0.56, 0.95), (0.60, 0.75), (0.55, 0.0)],
                         [(0.55, 0.0), (0.65, 0.55), (0.80, 0.92), (0.91, 0.95), (0.95, 0.75), (0.92, 0.25),
                          (0.95, 0.08), (1.03, 0.07), (1.10, L)])]),
    # i：往上挑到小寫字高、折下來、底部轉彎往上出去；再點一個點
    "i": (0.36, [_stroke([(0.0, L), (0.10, 0.32), (0.18, H)],
                         [(0.18, H), (0.14, 0.25), (0.15, 0.07), (0.22, 0.0), (0.30, 0.05), (0.36, L)]),
                 _dot(0.20, 0.80)]),
    # s：往上挑到尖、肚子往右下繞、底部往左捲回來收尾
    "s": (0.42, [_stroke([(0.0, L), (0.12, 0.35), (0.22, 0.62)],
                         [(0.22, 0.62), (0.30, 0.40), (0.36, 0.22), (0.32, 0.06), (0.20, 0.0), (0.09, 0.03),
                          (0.06, 0.11), (0.13, 0.13)])]),
    " ": (0.34, []),
    # L：右上一個小圈起筆、往左下彎到底、在底部打一個圈，再沿著基線往右甩出去連到下一個字
    "L": (0.80, [_stroke([(0.36, 0.86), (0.48, 0.92), (0.54, 1.0), (0.47, 1.06), (0.36, 1.01), (0.31, 0.85),
                          (0.24, 0.42), (0.17, 0.16), (0.10, 0.05), (-0.01, 0.0), (-0.10, 0.07), (-0.06, 0.19),
                          (0.06, 0.16), (0.22, 0.05), (0.45, 0.0), (0.62, 0.02), (0.72, 0.07), (0.80, L)])]),
    # a：連筆往上繞到頂、逆時針畫圓肚子、回到頂端再直直往下、底部往上出去
    "a": (0.58, [_stroke([(0.0, L), (0.14, 0.40), (0.30, 0.53), (0.42, 0.50)],
                         [(0.42, 0.50), (0.28, 0.55), (0.12, 0.42), (0.07, 0.18), (0.15, 0.02), (0.28, 0.04),
                          (0.38, 0.22), (0.44, H)],
                         [(0.44, H), (0.39, 0.20), (0.40, 0.05), (0.47, 0.0), (0.53, 0.05), (0.58, L)])]),
    # b：連筆往上打一個長圈、直下到底、往右繞出肚子，頂端打一個小結收尾
    "b": (0.55, [_stroke([(0.0, L), (0.12, 0.42), (0.26, 0.78), (0.30, 0.98), (0.24, 1.05), (0.16, 0.95),
                          (0.13, 0.65), (0.11, 0.30), (0.12, 0.06), (0.22, 0.0), (0.36, 0.06), (0.43, 0.28),
                          (0.40, 0.46), (0.29, 0.53), (0.20, 0.45), (0.26, 0.36), (0.40, 0.39), (0.52, 0.46)])]),
}
del H, L

# 標題大寫字：字寬 + 字距 0.14 = 下一個字往右移多少；每個字從左上 / 上面起筆（照一般寫大寫字的筆順），
# 直線的字（L A W M）尖角折回，圓的字（C S）一筆滑過去。斜體前的座標
_GAP = 0.14
TITLE_GLYPHS = {
    # C：右上起筆，逆時針繞大半圈，收在右下（開口朝右）
    "C": (0.58 + _GAP, [_title(_arc(0.31, 0.5, 0.31, 0.5, 42.0, 318.0, 11))]),
    # L：直下，到底折向右
    "L": (0.46 + _GAP, [_title([(0.04, 1.0), (0.04, 0.0)], [(0.04, 0.0), (0.46, 0.0)])]),
    # A：左下往上到尖、折下到右下；再補一橫
    "A": (0.62 + _GAP, [_title([(0.0, 0.0), (0.31, 1.0)], [(0.31, 1.0), (0.62, 0.0)]),
                        _title([(0.12, 0.36), (0.50, 0.36)])]),
    # W：一筆四折，中間的尖比兩邊低
    "W": (0.80 + _GAP, [_title([(0.0, 1.0), (0.18, 0.0)], [(0.18, 0.0), (0.40, 0.72)],
                               [(0.40, 0.72), (0.62, 0.0)], [(0.62, 0.0), (0.80, 1.0)])]),
    # S：右上起筆，往左上繞、斜過中間、往右下繞，收在左下
    "S": (0.52 + _GAP, [_title([(0.50, 0.84), (0.40, 0.97), (0.25, 1.0), (0.09, 0.94), (0.04, 0.78),
                                (0.12, 0.62), (0.28, 0.54), (0.44, 0.44), (0.52, 0.26), (0.46, 0.08),
                                (0.28, 0.0), (0.12, 0.03), (0.0, 0.16)])]),
    # M：左下往上、折下到中間的尖（不碰到基線）、折上、再直下到右下
    "M": (0.74 + _GAP, [_title([(0.0, 0.0), (0.04, 1.0)], [(0.04, 1.0), (0.37, 0.30)],
                               [(0.37, 0.30), (0.70, 1.0)], [(0.70, 1.0), (0.74, 0.0)])]),
    " ": (0.40, []),
}
del _GAP

FONTS = {"script": GLYPHS, "title": TITLE_GLYPHS}


def text_bounds(text, font="script"):
    """排版後（斜體）所有筆畫的範圍 (u_min, u_max, v_min, v_max)，字高 = 1"""
    pts = np.array([q for _, uv in _layout_uv(text, font) for q in uv])
    return float(pts[:, 0].min()), float(pts[:, 0].max()), float(pts[:, 1].min()), float(pts[:, 1].max())


def text_width(text, font="script"):
    """排版後的總寬（字高 = 1）"""
    u0, u1, _, _ = text_bounds(text, font)
    return u1 - u0


def _layout_uv(text, font="script"):
    glyphs = FONTS[font]
    out, u0 = [], 0.0
    for i, ch in enumerate(text):
        adv, strokes = glyphs[ch]
        for stroke in strokes:
            uv = np.asarray(stroke, dtype=float)
            out.append((i, np.column_stack([u0 + uv[:, 0], uv[:, 1]])))
        u0 += adv
    return out


def layout(text, plane_x, y_center, z0, em, font="script"):
    """[(第幾個字, (N, 3) 世界座標折線), ...]：整串字左右置中在 y_center、z0 = 基線、em = 大寫字高 (m)"""
    u0, u1, _, _ = text_bounds(text, font)
    y0 = y_center - 0.5 * (u0 + u1) * em
    return [(i, np.column_stack([np.full(len(uv), plane_x), y0 + uv[:, 0] * em, z0 + uv[:, 1] * em]))
            for i, uv in _layout_uv(text, font)]


def _split_corners(pts, corner_deg=CORNER_DEG):
    """折線在轉角（方向變超過 corner_deg）切開：每一段各自加減速，轉角停一下"""
    d = np.diff(pts, axis=0)
    keep = np.linalg.norm(d, axis=1) > 1e-9
    pts = np.vstack([pts[:1], pts[1:][keep]])
    if len(pts) < 3:
        return [pts]
    d = np.diff(pts, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    cos = np.clip(np.sum(d[:-1] * d[1:], axis=1), -1.0, 1.0)
    cuts = [k + 1 for k, c in enumerate(cos) if c < np.cos(np.radians(corner_deg))]
    out, a = [], 0
    for b in cuts + [len(pts) - 1]:
        out.append(pts[a:b + 1])
        a = b
    return out


@dataclass
class Segment:
    pts: np.ndarray         # (N, 3) 折線
    dur: float              # 秒
    pen: bool               # True = 下筆（留痕跡）
    letter: int             # 第幾個字（提筆移動 = 下一筆屬於的字）
    stroke: int             # 第幾筆（提筆 = -1）；轉角切開的幾段屬於同一筆，痕跡連在一起
    cum: np.ndarray = None  # 每個點的累積長度

    def __post_init__(self):
        self.cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self.pts, axis=0), axis=1))])

    def at(self, tau):
        """這一段走到第 tau 秒的位置（smoothstep：起點、終點速度都是 0）"""
        x = min(max(tau / self.dur, 0.0), 1.0) if self.dur > 0 else 1.0
        s = x * x * (3.0 - 2.0 * x) * self.cum[-1]
        k = int(np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.pts) - 2)) if len(self.pts) > 1 else 0
        if len(self.pts) == 1:
            return self.pts[0].copy()
        seg = self.cum[k + 1] - self.cum[k]
        f = 0.0 if seg <= 0 else (s - self.cum[k]) / seg
        return self.pts[k] + f * (self.pts[k + 1] - self.pts[k])


def _seg(pts, speed, **kw):
    pts = np.asarray(pts, dtype=float)
    length = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) if len(pts) > 1 else 0.0
    return Segment(pts, max(1.5 * length / speed, MIN_SEG_SEC), **kw)       # smoothstep 最快 = 1.5 倍平均速度


class WritingPlan:
    """從 start 開始寫 text 的整段路徑；pose(t) 回傳第 t 秒的目標點、有沒有下筆、第幾個字 / 第幾筆"""

    def __init__(self, text, start, plane_x, y_center, z0, em, speed=0.15, travel_speed=0.2, settle=0.3, rest=None,
                 font="script"):
        self.text = text
        strokes = layout(text, plane_x, y_center, z0, em, font)
        start = np.asarray(start, dtype=float)
        segs = []
        first = strokes[0][1][0]
        lift = np.array([start[0], start[1], max(start[2], first[2])])     # 先往上抬，再水平移過去
        segs.append(_seg([start, lift, first], travel_speed, pen=False, letter=0, stroke=-1))
        cur = first
        for k, (letter, pts) in enumerate(strokes):
            if np.linalg.norm(pts[0] - cur) > 1e-6:
                segs.append(_seg([cur, pts[0]], travel_speed, pen=False, letter=letter, stroke=-1))
            if settle > 0:
                segs.append(Segment(np.array([pts[0], pts[0]]), settle, pen=False, letter=letter, stroke=-1))
            for piece in _split_corners(pts):
                segs.append(_seg(piece, speed, pen=True, letter=letter, stroke=k))
            cur = pts[-1]
        if rest is not None:
            segs.append(_seg([cur, np.asarray(rest, dtype=float)], travel_speed, pen=False, letter=len(text) - 1,
                             stroke=-1))
        self.segments = segs
        self.ends = np.cumsum([s.dur for s in segs])
        self.total = float(self.ends[-1])
        self.pen_end = float(max(e for e, s in zip(self.ends, segs) if s.pen))     # 最後一筆寫完的時間
        self.n_strokes = len(strokes)

    def pose(self, t):
        """(位置, 下筆, 第幾個字, 第幾筆, 寫完了沒)；超過 total 停在最後一點"""
        i = int(np.searchsorted(self.ends, t, side="right"))
        if i >= len(self.segments):
            s = self.segments[-1]
            return s.pts[-1].copy(), False, len(self.text) - 1, -1, True
        s = self.segments[i]
        t0 = self.ends[i] - s.dur
        return s.at(t - t0), s.pen, s.letter, s.stroke, False
