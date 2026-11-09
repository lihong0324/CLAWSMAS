"""Native screen-two dashboard for the 1920 × 1080 dual-screen layout.

The camera is fitted without cropping; mapper landmarks remain in source pixels.
Only the private video copy receives overlays, so stale-frame redraws are safe.
"""

import cv2
import numpy as np

from gesture_logic import LEFT_CAMERA
from hud import Hud, TextRenderer, Image, _ascii, _blit, _hex

if Image is not None:
    from PIL import ImageDraw, ImageFont


PAPER = _hex("#f3f2f2")
INK = _hex("#201e1d")
RED = _hex("#ec3013")
LABEL = _hex("#ae1800")
MUTED = _hex("#444141")
DISABLED = _hex("#858180")


class FlatTextRenderer(TextRenderer):
    """Reuse the existing font discovery and bounded cache, without text strokes."""

    def _font(self, size, weight):
        try:
            return super()._font(size, weight)
        except OSError:
            # A user-supplied TTF has no CJK collection index 3.
            path, _ = self._paths.get(weight) or next(iter(self._paths.values()))
            font = ImageFont.truetype(path, size, index=0)
            self._fonts[(size, weight)] = font
            return font

    def _render(self, text, size, color, weight):
        key = (text, size, color, weight)
        patch = self._cache.get(key)
        if patch is not None:
            self._cache.move_to_end(key)
            return patch
        font = self._font(size, weight)
        left, top, right, bottom = font.getbbox(text)
        img = Image.new("RGBA", (max(right - left, 1) + 4, max(bottom - top, 1) + 4))
        ImageDraw.Draw(img).text((2 - left, 2 - top), text, font=font,
                                 fill=(*color[::-1], 255))
        patch = np.array(img)[:, :, [2, 1, 0, 3]]
        self._cache[key] = patch
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return patch

    def size(self, text, size, weight="light"):
        return self._size_px(str(text), max(int(size), 10), weight)

    def put(self, img, text, org, size=20, color=INK, anchor="lt", weight="light"):
        text, size = str(text), max(int(size), 10)
        tw, th = self.size(text, size, weight)
        x, y = int(org[0]), int(org[1])
        x -= {"l": 0, "c": tw // 2, "r": tw}[anchor[0]]
        y -= {"t": 0, "m": th // 2, "b": th}[anchor[1]]
        if not self.cjk:
            cv2.putText(img, _ascii(text), (x, y + th), cv2.FONT_HERSHEY_SIMPLEX,
                        size / 32.0, color, 1, cv2.LINE_AA)
        else:
            _blit(img, self._render(text, size, color, weight), x, y)


class DashboardHud(Hud):
    WIDTH, HEIGHT, HEADER, CAMERA_WIDTH = 1920, 1080, 88, 1320

    def __init__(self, mapper_cfg, font_path=None):
        super().__init__(mapper_cfg, font_path)
        self.video_text = self.text
        self.text = FlatTextRenderer(font_path)
        self.camera_rect = None
        self._source_size = None

    def camera_point(self, x, y):
        """Map dashboard pixels back to the source; exclude bars and panels."""
        if self.camera_rect is None:
            return None
        x0, y0, x1, y1 = self.camera_rect
        if not (x0 <= x < x1 and y0 <= y < y1):
            return None
        width, height = self._source_size
        return ((x - x0) * width / (x1 - x0), (y - y0) * height / (y1 - y0))

    def draw(self, frame, mapper, out, info):
        """Return a fresh 1920×1080 BGR dashboard; never mutate the input frame."""
        height, width = frame.shape[:2]
        if width <= 0 or height <= 0:
            raise ValueError("The dashboard requires a nonempty camera frame")
        self.buttons = []
        canvas = np.full((self.HEIGHT, self.WIDTH, 3), PAPER, np.uint8)
        canvas[self.HEADER:, :self.CAMERA_WIDTH] = INK
        video = frame.copy()
        stale = bool(info.get("camera_stale") or info.get("camera_error"))
        if stale:
            video = cv2.convertScaleAbs(video, alpha=0.42)
        else:
            self._video_overlays(video, mapper, out, info)
        scale = min(self.CAMERA_WIDTH / width, (self.HEIGHT - self.HEADER) / height)
        fitted_w = min(self.CAMERA_WIDTH, max(1, round(width * scale)))
        fitted_h = min(self.HEIGHT - self.HEADER, max(1, round(height * scale)))
        x0 = (self.CAMERA_WIDTH - fitted_w) // 2
        y0 = self.HEADER + (self.HEIGHT - self.HEADER - fitted_h) // 2
        self.camera_rect = (x0, y0, x0 + fitted_w, y0 + fitted_h)
        self._source_size = (width, height)
        canvas[y0:y0 + fitted_h, x0:x0 + fitted_w] = cv2.resize(
            video, (fitted_w, fitted_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        self._header(canvas, info, stale)
        if info.get("mode", "play") == "pro":
            self._parameters(canvas, info)
        else:
            self._play_sidebar(canvas, mapper, out, info, stale)
        self._notices(canvas, mapper, out, info, stale)
        cv2.line(canvas, (self.CAMERA_WIDTH, self.HEADER), (self.CAMERA_WIDTH, self.HEIGHT), INK, 2)
        return canvas

    def _video_overlays(self, video, mapper, out, info):
        h, w = video.shape[:2]
        scale = h / 720.0
        pro = info.get("mode") == "pro"
        telem = info.get("telem") if info.get("isaac_ok") else None
        flat_text = self.text
        self.text = self.video_text
        try:
            if pro:
                panels = [self._grip_rect(w, h, scale), self._arm_rect(w, h, scale)]
                if telem:
                    x0, y0, x1, y1 = self._minimap_rect(w, h, scale)
                    panels.append((x0 - int(10 * scale), y0 - int(28 * scale),
                                   x1 + int(50 * scale), y1 + int(44 * scale)))
                overlay = video.copy()
                for x0, y0, x1, y1 in panels:
                    cv2.rectangle(overlay, (x0, y0), (x1, y1), INK, -1)
                cv2.addWeighted(overlay, 0.84, video, 0.16, 0, dst=video)
            self._draw_home_zones(video, mapper, w, h, scale)
            for hand in (mapper.left, mapper.right):
                if hand.present and hand.landmarks is not None:
                    self._draw_skeleton(video, hand.landmarks, PAPER, scale)
            # Disabled motion still allows the player to see detected landmarks.
            active = info.get("isaac_ok") and not info.get("paused") and not info.get("calib")
            if active:
                if self.cfg.arm_mode == "rate":
                    self._draw_arm_stick(video, mapper, out, w, h, scale)
                elif info.get("mode") == "pro":
                    self._draw_right_marker(video, mapper, out, w, h, scale)
                self._draw_camera_stick(video, mapper, scale)
            if pro:
                local_info = dict(info, telem=telem)
                self._draw_grip(video, mapper, out, local_info, w, h, scale)
                self._draw_arm(video, mapper, out, local_info, w, h, scale)
                if telem:
                    self._draw_minimap(video, telem, self._minimap_rect(w, h, scale), scale)
        finally:
            self.text = flat_text

    def _header(self, img, info, stale):
        cv2.rectangle(img, (32, 34), (51, 53), RED, -1)
        self.text.put(img, "夾爪手勢", (68, 44), 28, anchor="lm", weight="regular")
        cv2.line(img, (240, 0), (240, self.HEADER), INK, 2)
        cv2.rectangle(img, (272, 26), (357, 62), INK, -1)
        self.text.put(img, "螢幕 2", (314, 44), 20, PAPER, "cm", "regular")
        self.text.put(img, "前置鏡頭", (372, 44), 20, anchor="lm", weight="regular")
        cv2.line(img, (496, 0), (496, self.HEADER), INK, 2)
        for x in (1320, 1620):
            cv2.line(img, (x, 0), (x, self.HEADER), INK, 2)
        ok = bool(info.get("isaac_ok"))
        cv2.rectangle(img, (1352, 38), (1363, 49), INK if ok else RED, -1)
        self.text.put(img, "Isaac Sim 已連線" if ok else "Isaac Sim 未連線",
                      (1376, 44), 20, INK if ok else LABEL, "lm")
        cv2.rectangle(img, (1652, 38), (1663, 49), RED if stale else INK, -1)
        fps = max(float(info.get("fps") or 0), 0)
        tracking = "手部追蹤已中斷" if stale else f"手部追蹤 {fps:.0f} FPS"
        self.text.put(img, tracking, (1676, 44), 20, LABEL if stale else INK, "lm")
        if info.get("rec") is not None:
            seconds = max(0, int(info["rec"]))
            cv2.circle(img, (544, 44), 7, RED, -1, cv2.LINE_AA)
            self.text.put(img, f"錄影 {seconds // 60}:{seconds % 60:02d}  ·  V 停止",
                          (562, 44), 20, LABEL, "lm", "regular")
        cv2.line(img, (0, self.HEADER), (self.WIDTH, self.HEADER), INK, 2)

    def _operation(self, mapper, out, info, stale):
        if stale:
            return "影像中斷", "請確認相機連線，恢復後重新放入右手"
        if info.get("paused"):
            return "暫停中", "按空白鍵繼續遊玩"
        if info.get("calib"):
            return "手部校正中", "請跟著鏡頭畫面的指示完成校正"
        if not info.get("isaac_ok"):
            return "等待 Isaac Sim", "模擬器連線後即可開始操作"
        if mapper.left.present and mapper.left.mode == LEFT_CAMERA:
            return "調整視角", "左手左右移動環繞，上下移動縮放"
        if out.clutch:
            if self.cfg.arm_mode == "rate":
                return "手臂跟著右手（搖桿）", "手離中心越遠移得越快，回到中間就停"
            return "手臂跟著右手", "右手移動多少，手臂就跟著移動"
        if out.waiting_right:
            return "等待右手", "把右手放進畫面，繼續操作手臂"
        if self.cfg.clutch_mode == "one_hand":
            return "手臂停住", ("把右手放到右邊的圓圈，開始操作" if self.cfg.home_zone
                                   else "把右手放進畫面，開始操作")
        return "手臂停住", "左手握拳開始跟隨，比食指調整視角"

    def _play_sidebar(self, img, mapper, out, info, stale):
        x = 1352
        self.text.put(img, "目前操作", (x, 120), 16, LABEL, weight="regular")
        title, hint = self._operation(mapper, out, info, stale)
        self.text.put(img, title, (x, 160), 36, weight="regular")
        self._paragraph(img, hint, x, 222, 528, 22, MUTED, 34)
        if mapper.grip_locked:
            self.text.put(img, "夾爪鎖定中 · G 解鎖", (x, 295), 17, LABEL)
        cv2.line(img, (1320, 328), (1920, 328), INK, 2)
        self.text.put(img, "手部偵測", (x, 360), 16, LABEL, weight="regular")
        for y, name, hand in ((415, "左手", mapper.left), (467, "右手", mapper.right)):
            detected = hand.present and not stale
            self.text.put(img, name, (x, y), 24, anchor="lm", weight="regular")
            status = "影像中斷" if stale else ("已偵測" if detected else "未偵測")
            self.text.put(img, status, (1888, y), 24, INK if detected else MUTED, "rm")
            marker = 1888 - self.text.size(status, 24)[0] - 24
            cv2.rectangle(img, (marker, y - 7), (marker + 13, y + 6), RED if detected else DISABLED, -1)
        cv2.line(img, (1320, 526), (1920, 526), INK, 2)
        self._gift_panel(img, info.get("gift"), x, 558)
        cv2.line(img, (1320, 790), (1920, 790), INK, 2)
        self.text.put(img, "快捷鍵", (x, 822), 16, LABEL, weight="regular")
        shortcuts = (("H", "回原位", "h"), ("R", "重新開始", "r"), ("O", "張開夾爪", "o"),
                     ("空白", "繼續遊玩" if info.get("paused") else "暫停", " "),
                     ("P", "專業模式", "p"), ("Q", "離開", "q"))
        for i, (key_label, label, key) in enumerate(shortcuts):
            # Two columns of three keep every control reachable beside the gift panel.
            col, row = i % 2, i // 2
            x0, y = x + col * 276, 860 + row * 62
            cv2.rectangle(img, (x0, y), (x0 + 72, y + 42), INK, 2)
            self.text.put(img, key_label, (x0 + 36, y + 21), 18, anchor="cm", weight="regular")
            self.text.put(img, label, (x0 + 86, y + 21), 22, anchor="lm")
            self.buttons.append((x0, y, x0 + 260, y + 42, ("key", key)))

    def _gift_panel(self, img, gift, x, y):
        """掃碼換禮物：QR code、目前狀態、哪些禮物換過，以及復原按鈕（U）。"""
        self.text.put(img, "掃碼換禮物", (x, y), 16, LABEL, weight="regular")
        gift = gift or {}
        title, detail, swapped = gift.get("status") or ("禮物服務未啟動", "啟動 gift_server.py 後掃碼上傳照片", {})
        qr, size, top = gift.get("qr"), 170, y + 32
        cv2.rectangle(img, (x, top), (x + size, top + size), INK, 2)
        if qr is not None and qr.ndim == 3:
            patch = cv2.resize(qr, (size - 4, size - 4), interpolation=cv2.INTER_NEAREST)
            img[top + 2:top + size - 2, x + 2:x + size - 2] = patch
        else:
            self.text.put(img, "沒有", (x + size // 2, top + size // 2 - 14), 20, MUTED, "cm")
            self.text.put(img, "QR code", (x + size // 2, top + size // 2 + 14), 20, MUTED, "cm")
        tx = x + size + 22
        self.text.put(img, title, (tx, top + 4), 24, weight="regular")
        self._paragraph(img, detail, tx, top + 44, 1888 - tx, 17, MUTED, 24)
        names = {"cube": "方塊", "cylinder": "圓柱", "bar": "長條"}
        line = top + 100
        for name, info in list(swapped.items())[:3]:
            label = (info or {}).get("label") or "自製禮物"
            self.text.put(img, f"{names.get(name, name)} → {label}", (tx, line), 18, INK)
            line += 24
        self._flat_button(img, (tx, top + 128, 1888, top + 170), "U  復原原本禮物", ("gift_restore",),
                          enabled=True, size=20)

    def _flat_button(self, img, rect, label, action, enabled=True, size=20):
        x0, y0, x1, y1 = rect
        color = INK if enabled else DISABLED
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
        self.text.put(img, label, ((x0 + x1) // 2, (y0 + y1) // 2), size,
                      color, "cm", "regular")
        if enabled:
            self.buttons.append((*rect, action))

    def _parameters(self, img, info):
        self.text.put(img, "參數調整", (1352, 134), 28, anchor="lm", weight="regular")
        self._flat_button(img, (1720, 111, 1888, 157), "P  返回遊玩", ("key", "p"), size=20)
        self.text.put(img, "按 − / ＋ 調整，自動儲存；紅字表示已修改", (1352, 180), 17, MUTED, "lm")
        rows = info.get("params") or []
        row_height = min(68, 744 // max(len(rows), 1))
        for i, (key, label, value, enabled, default) in enumerate(rows):
            y = 210 + i * row_height
            self.text.put(img, label, (1352, y), 18, (LABEL if default else INK) if enabled else DISABLED)
            bottom = y + row_height - 8
            top = y + 25
            self._flat_button(img, (1352, top, 1398, bottom), "−", ("param", key, -1), enabled)
            self._flat_button(img, (1842, top, 1888, bottom), "＋", ("param", key, 1), enabled)
            self.text.put(img, value, (1620, (top + bottom) // 2), 20,
                          INK if enabled else DISABLED, "cm", "regular")
        self._flat_button(img, (1352, 980, 1888, 1028), "全部恢復預設值", ("reset",))
        if not info.get("isaac_ok"):
            self.text.put(img, "Isaac 未連線，灰色參數暫時無法調整", (1352, 1052), 16, LABEL, "lm")

    def _paragraph(self, img, text, x, y, width, size, color, line_height):
        """Wrap CJK or Latin notices without spilling across the sidebar border."""
        lines, current = [], ""
        for char in str(text):
            if char == "\n" or self.text.size(current + char, size)[0] > width:
                lines.append(current)
                current = "" if char == "\n" else char
            else:
                current += char
        if current:
            lines.append(current)
        for i, line in enumerate(lines):
            self.text.put(img, line, (x, y + i * line_height), size, color)
        return len(lines) * line_height

    def _notice(self, img, title, subtitle, y, accent=RED):
        """A clear, camera-only notice; returns its bottom for stacking."""
        x0, x1 = 32, 1288
        # Titles are short; arbitrary camera errors and instructions wrap below.
        subtitle_lines = max(1, (self.text.size(subtitle, 22)[0] + 1187) // 1188) if subtitle else 0
        height = 66 + 32 * subtitle_lines
        cv2.rectangle(img, (x0, y), (x1, y + height), PAPER, -1)
        cv2.rectangle(img, (x0, y), (x1, y + height), INK, 2)
        cv2.rectangle(img, (x0, y), (x0 + 7, y + height), accent, -1)
        self.text.put(img, title, (x0 + 28, y + 20), 28, INK, weight="regular")
        if subtitle:
            self._paragraph(img, subtitle, x0 + 28, y + 61, 1188, 22, MUTED, 32)
        return y + height + 14

    def _notices(self, img, mapper, out, info, stale):
        y = 116
        if stale:
            y = self._notice(img, "相機影像中斷", info.get("camera_error") or "等待相機恢復，手部追蹤已停止", y)
        if info.get("paused"):
            y = self._notice(img, "暫停中", "按空白鍵繼續遊玩", y)
        if not info.get("isaac_ok"):
            y = self._notice(img, "等待 Isaac Sim", "請啟動模擬器，連線後即可操作", y)
        calib = info.get("calib")
        if calib:
            step, phase, progress = calib["progress"]
            title = f"手部校正 {step + 1} / {calib.get('total', 2)} · " + ("準備" if phase == "prep" else "量測中")
            instruction = calib["instruction"]
            if calib.get("warning"):
                instruction += "　·　" + calib["warning"]
            bottom = self._notice(img, title, instruction, y)
            cv2.rectangle(img, (61, bottom - 25), (1258, bottom - 20), DISABLED, -1)
            cv2.rectangle(img, (61, bottom - 25), (61 + round(1197 * float(np.clip(progress, 0, 1))), bottom - 20), RED, -1)
            y = bottom
        for key in ("notice", "flash"):
            if info.get(key):
                y = self._notice(img, "操作提示", info[key], y, INK)
        if not stale and out.home_progress > 0 and not calib:
            self.text.put(img, f"回原位 {out.home_progress * 100:.0f}%", (660, 584), 32, PAPER, "cm", "regular")
        tut = info.get("tutorial")
        if tut:
            title = f"新手教學 {tut['index']} / {tut['total']} · {tut['title']}"
            hint = tut["hint"] + ("" if tut["done"] else "　（T 跳過）")
            self._notice(img, title, hint, max(y, 930), INK)
        elif not stale and info.get("isaac_ok") and not info.get("paused") and not calib:
            telem = info.get("telem") or {}
            message = None
            if telem.get("attached") or (telem.get("game") or {}).get("held"):
                message = "夾住了！張開手就放下"
            elif telem.get("assist_block"):
                message = "沒夾好：手張開再夾一次"
            elif telem.get("grab_ready"):
                message = "可以夾了：握拳！"
            elif telem.get("grab_above"):
                message = "再往下一點，套住物體才能夾"
            elif telem.get("slow", 1.0) < 0.9:
                message = "靠近物體：手臂放慢"
            if message:
                self._notice(img, "夾取提示", message, max(y, 930), INK)
