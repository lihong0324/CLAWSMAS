"""Native screen-two dashboard for the 1920 × 1080 dual-screen layout.

The camera is fitted without cropping; mapper landmarks remain in source pixels.
Only the private video copy receives overlays, so stale-frame redraws are safe.
A 16:9 camera fills the 1520 × 855 video area exactly (no letterbox); the strip
below it shows the round: time left, score and which gifts are in the basket.
"""

import cv2
import numpy as np

from gesture_logic import LEFT_CAMERA
from hud import OBJECT_NAMES, Hud, TextRenderer, Image, _ascii, _blit, _hex, result_text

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
    WIDTH, HEIGHT, HEADER, CAMERA_WIDTH = 1920, 1080, 88, 1520
    VIDEO_BOTTOM = HEADER + CAMERA_WIDTH * 9 // 16     # 943：16:9 鏡頭剛好填滿，下面是遊戲狀態列
    SIDE_X, SIDE_R = CAMERA_WIDTH + 32, WIDTH - 32     # 右欄內容的左右邊界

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
        canvas[self.HEADER:self.VIDEO_BOTTOM, :self.CAMERA_WIDTH] = INK
        video = frame.copy()
        stale = bool(info.get("camera_stale") or info.get("camera_error"))
        if stale:
            video = cv2.convertScaleAbs(video, alpha=0.42)
        else:
            self._video_overlays(video, mapper, out, info)
        video_h = self.VIDEO_BOTTOM - self.HEADER
        scale = min(self.CAMERA_WIDTH / width, video_h / height)
        fitted_w = min(self.CAMERA_WIDTH, max(1, round(width * scale)))
        fitted_h = min(video_h, max(1, round(height * scale)))
        x0 = (self.CAMERA_WIDTH - fitted_w) // 2
        y0 = self.HEADER + (video_h - fitted_h) // 2
        self.camera_rect = (x0, y0, x0 + fitted_w, y0 + fitted_h)
        self._source_size = (width, height)
        canvas[y0:y0 + fitted_h, x0:x0 + fitted_w] = cv2.resize(
            video, (fitted_w, fitted_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        self._header(canvas, info, stale)
        self._status_strip(canvas, info)
        if info.get("mode", "play") == "pro":
            self._parameters(canvas, info)
        else:
            self._play_sidebar(canvas, mapper, out, info, stale)
        self._notices(canvas, mapper, out, info, stale)
        if out.rude and not stale:
            self._rude_banner(canvas)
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
            startup_wait = info.get("stage") in ("calib", "ready", "result")
            if info.get("calib") or info.get("stage") == "calib":
                self._draw_calib_zone(video, mapper, info.get("calib"), w, h, scale)
            elif not startup_wait:
                self._draw_home_zones(video, mapper, w, h, scale)
            for hand in (mapper.left, mapper.right):
                if hand.present and hand.landmarks is not None:
                    self._draw_skeleton(video, hand.landmarks, PAPER, scale)
            # Disabled motion still allows the player to see detected landmarks.
            active = info.get("isaac_ok") and not info.get("paused") and not info.get("calib") and not startup_wait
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
        self.text.put(img, "CLAWSMAS", (68, 44), 28, anchor="lm", weight="regular")
        cv2.line(img, (240, 0), (240, self.HEADER), INK, 2)
        cv2.rectangle(img, (272, 26), (357, 62), INK, -1)
        self.text.put(img, "螢幕 2", (314, 44), 20, PAPER, "cm", "regular")
        self.text.put(img, "前置鏡頭", (372, 44), 20, anchor="lm", weight="regular")
        cv2.line(img, (496, 0), (496, self.HEADER), INK, 2)
        x_isaac, x_track = self.CAMERA_WIDTH - 300, self.CAMERA_WIDTH
        for x in (x_isaac, x_track):
            cv2.line(img, (x, 0), (x, self.HEADER), INK, 2)
        ok = bool(info.get("isaac_ok"))
        cv2.rectangle(img, (x_isaac + 32, 38), (x_isaac + 43, 49), INK if ok else RED, -1)
        self.text.put(img, "Isaac Sim 已連線" if ok else "Isaac Sim 未連線",
                      (x_isaac + 56, 44), 20, INK if ok else LABEL, "lm")
        cv2.rectangle(img, (x_track + 32, 38), (x_track + 43, 49), RED if stale else INK, -1)
        fps = max(float(info.get("fps") or 0), 0)
        tracking = "手部追蹤已中斷" if stale else f"手部追蹤 {fps:.0f} FPS"
        self.text.put(img, tracking, (x_track + 56, 44), 20, LABEL if stale else INK, "lm")
        if info.get("rec") is not None:
            seconds = max(0, int(info["rec"]))
            cv2.circle(img, (544, 44), 7, RED, -1, cv2.LINE_AA)
            self.text.put(img, f"錄影 {seconds // 60}:{seconds % 60:02d}  ·  V 停止",
                          (562, 44), 20, LABEL, "lm", "regular")
        cv2.line(img, (0, self.HEADER), (self.WIDTH, self.HEADER), INK, 2)

    def _operation(self, mapper, out, info, stale):
        if stale:
            return "影像中斷", "請確認相機連線，恢復後重新放入右手"
        if info.get("stage") == "result":
            return "本局結束", "按空白鍵或點「重新開始」，換下一位玩家"
        if info.get("stage") == "ready":
            return "準備好了", "按空白鍵開始遊戲（2 分鐘）"
        if info.get("stage") == "calib" and not info.get("calib"):
            return "等待手部校正", "按 K 開始校正，或點跳過校正"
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
        x, right = self.SIDE_X, self.SIDE_R
        self.text.put(img, "目前操作", (x, 120), 16, LABEL, weight="regular")
        title, hint = self._operation(mapper, out, info, stale)
        self.text.put(img, title, (x, 160), 30, weight="regular")
        self._paragraph(img, hint, x, 214, right - x, 21, MUTED, 31)
        if mapper.grip_locked:
            self.text.put(img, "夾爪鎖定中 · G 解鎖", (x, 295), 17, LABEL)
        cv2.line(img, (self.CAMERA_WIDTH, 328), (self.WIDTH, 328), INK, 2)
        self.text.put(img, "手部偵測", (x, 360), 16, LABEL, weight="regular")
        for y, name, hand in ((415, "左手", mapper.left), (467, "右手", mapper.right)):
            detected = hand.present and not stale
            self.text.put(img, name, (x, y), 24, anchor="lm", weight="regular")
            status = "影像中斷" if stale else ("已偵測" if detected else "未偵測")
            self.text.put(img, status, (right, y), 24, INK if detected else MUTED, "rm")
            marker = right - self.text.size(status, 24)[0] - 24
            cv2.rectangle(img, (marker, y - 7), (marker + 13, y + 6), RED if detected else DISABLED, -1)
        cv2.line(img, (self.CAMERA_WIDTH, 526), (self.WIDTH, 526), INK, 2)
        self.text.put(img, "快捷鍵", (x, 558), 16, LABEL, weight="regular")
        stage = info.get("stage")
        space_label = {"ready": "開始遊戲", "result": "下一位玩家"}.get(
            stage, "繼續遊玩" if info.get("paused") else "暫停")
        shortcuts = (("H", "回原位", "h"), ("B", "雙手回預設", "b"),
                     ("R", "重新開始", "r"), ("O", "張開夾爪", "o"),
                     ("空白", space_label, " "),
                     ("J", "換回手勢" if self.hide_home_zones else "換成手把", "j"),   # hide_home_zones = 手把模式
                     ("S", "問卷", "s"), ("C", "視角回預設", "c"),
                     ("G", "鎖住夾爪", "g"), ("K", "校正手部", "k"),
                     ("T", "教學", "t"), ("V", "錄影", "v"),
                     ("M", "鏡像", "m"), ("F", "全螢幕", "f"),
                     ("−", "手臂變慢", "-"), ("＋", "手臂變快", "="),
                     ("P", "專業模式", "p"), ("Q", "離開", "q"))
        col_w = (right - x + 16) // 2
        for i, (key_label, label, key) in enumerate(shortcuts):
            x0, y = x + (i % 2) * col_w, 588 + (i // 2) * 52
            cv2.rectangle(img, (x0, y), (x0 + 54, y + 40), INK, 2)
            self.text.put(img, key_label, (x0 + 27, y + 20), 17 if len(key_label) > 1 else 20,
                          anchor="cm", weight="regular")
            self.text.put(img, label, (x0 + 64, y + 20), 19, anchor="lm")
            self.buttons.append((x0, y, x0 + col_w - 16, y + 40, ("key", key)))

    def _flat_button(self, img, rect, label, action, enabled=True, size=20):
        x0, y0, x1, y1 = rect
        color = INK if enabled else DISABLED
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
        self.text.put(img, label, ((x0 + x1) // 2, (y0 + y1) // 2), size,
                      color, "cm", "regular")
        if enabled:
            self.buttons.append((*rect, action))

    def _parameters(self, img, info):
        x, right = self.SIDE_X, self.SIDE_R
        self.text.put(img, "專業模式", (x, 134), 28, anchor="lm", weight="regular")
        self._flat_button(img, (right - 150, 111, right, 157), "P  返回遊玩", ("key", "p"), size=20)
        pages = info.get("pages") or (("params", "參數"),)
        page = info.get("page", "params")
        tab_w = (right - x) // len(pages)
        for i, (name, label) in enumerate(pages):
            rect = (x + i * tab_w, 170, x + (i + 1) * tab_w - (0 if i == len(pages) - 1 else 8), 210)
            if name == page:                        # 目前這一頁：實心
                cv2.rectangle(img, rect[:2], rect[2:], INK, -1)
                self.text.put(img, label, ((rect[0] + rect[2]) // 2, 190), 20, PAPER, "cm", "regular")
            else:
                self._flat_button(img, rect, label, ("page", name))
        if page == "dance":
            self._dance_page(img, info)
            return
        rows = info.get("params") or []
        row_height = min(68, 744 // max(len(rows), 1))
        for i, (key, label, value, enabled, default) in enumerate(rows):
            y = 226 + i * row_height
            self.text.put(img, label, (x, y), 18, (LABEL if default else INK) if enabled else DISABLED)
            bottom = y + row_height - 8
            top = y + 25
            self._flat_button(img, (x, top, x + 46, bottom), "−", ("param", key, -1), enabled)
            self._flat_button(img, (right - 46, top, right, bottom), "＋", ("param", key, 1), enabled)
            self.text.put(img, value, ((x + right) // 2, (top + bottom) // 2), 20,
                          INK if enabled else DISABLED, "cm", "regular")
        self._flat_button(img, (x, 980, right, 1028), "全部恢復預設值", ("reset",))
        if not info.get("isaac_ok"):
            self.text.put(img, "Isaac 未連線，灰色參數暫時無法調整", (x, 1052), 16, LABEL, "lm")
        else:
            self.text.put(img, "−／＋ 調整，自動儲存；紅字 = 已修改", (x, 1052), 16, MUTED, "lm")

    def _dance_page(self, img, info):
        """手臂跳舞頁：一局結束時表演什麼（跳舞 / 寫字）、試跳 / 試寫，看目前跳到哪一段、寫到哪個字"""
        x, right = self.SIDE_X, self.SIDE_R
        view = info.get("dance") or {"state": "off", "moves": ()}
        state = view["state"]
        connected = state != "off"
        self._paragraph(img, "一局結束（結果畫面）時手臂會表演。\n試跳時手勢不會控制手臂。", x, 238, right - x, 18, MUTED, 27)
        y = 306
        for key, label, value, enabled, default in info.get("dance_rows") or []:
            self.text.put(img, label, (x, y), 18, INK if enabled else DISABLED)
            self._flat_button(img, (x, y + 25, x + 46, y + 69), "−", ("param", key, -1), enabled)
            self._flat_button(img, (right - 46, y + 25, right, y + 69), "＋", ("param", key, 1), enabled)
            self.text.put(img, value, ((x + right) // 2, y + 47), 20, INK if enabled else DISABLED, "cm", "regular")
            y += 84
        cv2.line(img, (self.CAMERA_WIDTH, y), (self.WIDTH, y), INK, 2)
        y += 20
        self.text.put(img, "狀態", (x, y), 16, LABEL, weight="regular")
        writing = view.get("style") == "write"
        status = {"off": "Isaac 未連線", "idle": "停住",
                  "test": "試寫字中" if writing else "試跳舞中",
                  "round": "寫字中（一局結束）" if writing else "跳舞中（一局結束）"}[state]
        self.text.put(img, status, (x, y + 26), 30, RED if state in ("test", "round") else INK, weight="regular")
        y += 92
        if writing:
            self._writing_progress(img, view, x, right, y)
        elif view.get("move") is not None:
            self._dance_moves(img, view, x, right, y)
        else:
            for i, (title, hint) in enumerate((("跳舞", "搖擺拍手 → 畫 8 字，16 秒一輪"),
                                               ("寫字", "在空中寫 Miis Lab 或 CLAWSMAS（上面「寫什麼字」切換），寫完筆跡慢慢消失"))):
                top = y + i * 118
                cv2.rectangle(img, (x, top), (right, top + 104), INK, 1)
                self.text.put(img, title, (x + 22, top + 14), 22, weight="regular")
                self._paragraph(img, hint, x + 22, top + 50, right - x - 40, 16, MUTED, 22)
        if state == "test":
            self._flat_button(img, (x, 920, right, 968), "停止，回原位", ("dance", "stop"))
        else:
            mid = (x + right) // 2
            self._flat_button(img, (x, 920, mid - 6, 968), "試跳舞", ("dance", "start"), connected)
            self._flat_button(img, (mid + 6, 920, right, 968), "試寫字", ("dance", "write"), connected)
        note = {"round": "一局結束的表演：下一位開始時會停", "off": "Isaac 連線後才能試"}.get(
            state, "寫完 / 換成跳舞 / 停止時，筆跡會慢慢消失")
        self.text.put(img, note, (x, 1000), 16, LABEL if state == "off" else MUTED, "lm")

    def _dance_moves(self, img, view, x, right, y):
        for i, (name, hint) in enumerate(view.get("moves") or ()):
            on = view["move"] == i
            top = y + i * 118
            cv2.rectangle(img, (x, top), (right, top + 104), INK, 3 if on else 1)
            if on:
                cv2.rectangle(img, (x, top), (x + 8, top + 104), RED, -1)
            self.text.put(img, f"{i + 1}. {name}", (x + 22, top + 14), 22, INK if on else MUTED, weight="regular")
            self.text.put(img, f"{view['move_sec']:.0f} 秒", (right - 16, top + 26), 17, MUTED, "rm")
            self._paragraph(img, hint, x + 22, top + 50, right - x - 40, 16, MUTED, 22)
            if on:
                frac = min(view["move_t"] / view["move_sec"], 1.0)
                cv2.rectangle(img, (x + 22, top + 90), (x + 22 + int((right - x - 44) * frac), top + 96), RED, -1)
        y += 118 * len(view.get("moves") or ()) + 10
        self.text.put(img, f"這一輪 {view['loop_t']:.1f} / {view['loop_sec']:.0f} 秒", (x, y), 18, anchor="lm")
        cv2.rectangle(img, (x, y + 22), (right, y + 30), INK, 1)
        cv2.rectangle(img, (x, y + 22), (x + int((right - x) * view["loop_t"] / view["loop_sec"]), y + 30), INK, -1)

    def _writing_progress(self, img, view, x, right, y):
        """要寫的字一個字一格：寫完的紅色、正在寫的底下畫線"""
        text, letter, done = view.get("text") or "", view.get("letter"), view.get("done")
        if text:
            cell = (right - x) // len(text)
            for i, ch in enumerate(text):
                cx = x + cell * i + cell // 2
                written = done or (letter is not None and i < letter)
                current = not done and letter == i
                self.text.put(img, ch, (cx, y + 40), 48, RED if written or current else DISABLED, "cm", "regular")
                if current:
                    cv2.rectangle(img, (cx - cell // 2 + 6, y + 78), (cx + cell // 2 - 6, y + 84), RED, -1)
        y += 112
        line = "寫完了，筆跡慢慢消失，等一下再寫一次" if done else (f"寫第 {letter + 1} 個字「{text[letter]}」"
                                                  if letter is not None and text else "移到寫字的位置")
        self.text.put(img, line, (x, y), 20, anchor="lm", weight="regular")
        cv2.rectangle(img, (x, y + 24), (right, y + 32), INK, 1)
        cv2.rectangle(img, (x, y + 24), (x + int((right - x) * view.get("progress", 0.0)), y + 32), INK, -1)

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

    def _notice_height(self, subtitle, actions=()):
        # Titles are short; arbitrary camera errors and instructions wrap below.
        inner = self.CAMERA_WIDTH - 64 - 68
        subtitle_lines = max(1, (self.text.size(subtitle, 22)[0] + inner - 1) // inner) if subtitle else 0
        return 66 + 32 * subtitle_lines + (50 if actions else 0)

    def _notice(self, img, title, subtitle, y, accent=RED, actions=()):
        """A clear, camera-only notice; returns its bottom for stacking."""
        x0, x1 = 32, self.CAMERA_WIDTH - 32
        height = self._notice_height(subtitle, actions)
        cv2.rectangle(img, (x0, y), (x1, y + height), PAPER, -1)
        cv2.rectangle(img, (x0, y), (x1, y + height), INK, 2)
        cv2.rectangle(img, (x0, y), (x0 + 7, y + height), accent, -1)
        self.text.put(img, title, (x0 + 28, y + 20), 28, INK, weight="regular")
        if subtitle:
            self._paragraph(img, subtitle, x0 + 28, y + 61, x1 - x0 - 68, 22, MUTED, 32)
        for i, (label, action) in enumerate(actions):
            x = x0 + 28 + i * 212
            self._flat_button(img, (x, y + height - 50, x + 200, y + height - 10), label, action)
        return y + height + 14

    def _rude_banner(self, img):
        """比中指：鏡頭畫面正中間，蓋在所有提示上面"""
        x0, y0, x1, y1 = self.camera_rect
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        bw, bh = min(720, x1 - x0 - 32), 128
        bx0, by0 = cx - bw // 2, cy - bh // 2
        cv2.rectangle(img, (bx0, by0), (bx0 + bw, by0 + bh), PAPER, -1)
        cv2.rectangle(img, (bx0, by0), (bx0 + bw, by0 + bh), RED, 6)
        self.text.put(img, "請勿對著螢幕比中指", (cx, cy), 48, RED, "cm", "regular")

    def _notices(self, img, mapper, out, info, stale):
        y = 116
        if stale:
            y = self._notice(img, "相機影像中斷", info.get("camera_error") or "等待相機恢復，手部追蹤已停止", y)
        if info.get("paused"):
            y = self._notice(img, "暫停中", "按空白鍵繼續遊玩", y)
        if info.get("busy"):
            y = self._notice(img, "另一個手勢程式正在控制 Isaac", "之前開的沒關？Isaac 只聽最新開的程式，請關掉舊的那個視窗", y)
        elif not info.get("isaac_ok"):
            y = self._notice(img, "等待 Isaac Sim", "請啟動模擬器，連線後即可操作", y)
        if out.too_far:
            y = self._notice(img, "手離鏡頭太遠", "請把手靠近鏡頭", y)
        calib = info.get("calib")
        stage = info.get("stage")
        if (stage in ("ready", "result") or (stage == "calib" and calib is None)) and info.get("notice"):   # 這幾個畫面下面會 return
            y = self._notice(img, "操作提示", info["notice"], y, INK)
        if stage == "calib" and calib is None:
            self._notice(img, "開始前：校正手部", "右手放進右邊的圓圈，按 K 開始；跟著圓圈上的指示張開、握拳，大約 7 秒",
                         y, actions=(("開始校正（K）", ("calib", "start")), ("跳過校正", ("calib", "skip"))))
            return
        if stage == "ready":
            self._notice(img, "準備好了！", "一局 2 分鐘：把桌上的禮物全部夾進籃子。開始時禮物放回原位、分數歸零", y,
                         actions=(("開始遊戲（空白鍵）", ("game", "start")),))
            return
        if stage == "result":
            self._result_card(img, info)
            return
        if calib:
            # 進度、手勢對不對畫在鏡頭畫面的圓圈上（_draw_calib_zone），這裡只寫這一步要做什麼
            step = calib["progress"][0]
            status = "把右手放進圓圈" if calib.get("waiting") else "量測中，保持不動"
            title = f"手部校正 {step + 1} / {calib.get('total', 2)} · {status}"
            y = self._notice(img, title, calib["instruction"], y, actions=(("跳過校正（K）", ("calib", "skip")),))
        for key in ("notice", "flash"):
            if info.get(key):
                y = self._notice(img, "操作提示", info[key], y, INK)
        tut = info.get("tutorial")
        if tut:
            title = f"新手教學 {tut['index']} / {tut['total']} · {tut['title']}"
            actions = () if tut["done"] else (("跳過教學（T）", ("tutorial", "skip")),)
            # 遊玩模式放在鏡頭畫面下方；專業模式下方是夾爪 / 手臂速度面板，改放上方
            bottom_y = self.VIDEO_BOTTOM - 16 - self._notice_height(tut["hint"], actions)
            self._notice(img, title, tut["hint"], y if info.get("mode") == "pro" else max(y, bottom_y), INK, actions)

    @staticmethod
    def _grab_hint(info):
        """夾取提示（狀態列最右邊那格）；教學中不顯示（教學那一行已經在講同一件事）"""
        if info.get("tutorial") or not info.get("isaac_ok") or info.get("paused") or info.get("calib") \
                or info.get("camera_stale") or info.get("camera_error") or info.get("stage") != "play":
            return None
        telem = info.get("telem") or {}
        if telem.get("attached") or (telem.get("game") or {}).get("held"):
            return "夾住了！張開手就放下"
        if telem.get("assist_block"):
            return "沒夾好：手張開再夾一次"
        if telem.get("grab_ready"):
            return "可以夾了：握拳！"
        if telem.get("grab_above"):
            return "再往下一點才能夾"
        if telem.get("slow", 1.0) < 0.9:
            return "靠近物體：手臂放慢"
        return None

    # ---- 一局遊戲 -------------------------------------------------------
    def _status_strip(self, img, info):
        """鏡頭下方：剩餘時間 / 分數 / 每個禮物放進籃子了沒有"""
        y0, y1 = self.VIDEO_BOTTOM, self.HEIGHT
        cy = (y0 + y1) // 2
        cv2.line(img, (0, y0), (self.CAMERA_WIDTH, y0), INK, 2)
        telem = info.get("telem") if info.get("isaac_ok") else None
        game = (telem or {}).get("game") or {}
        stage, state = info.get("stage"), game.get("state")
        duration = float(game.get("duration") or 120)
        if state == "playing" and stage == "play":
            left = max(float(game.get("time_left") or 0), 0)
            label, clock = "剩餘時間", int(np.ceil(left))
            urgent = left <= 10
        else:
            result = info.get("result") or game.get("result") or {}
            label = {"result": "本局結束", "ready": "準備開始"}.get(stage, "練習中（不計時）")
            clock = int(np.ceil(result.get("time_used", duration))) if stage == "result" else int(duration)
            urgent = False
        cells = (360, 300, 500)                         # 時間 / 分數 / 禮物 / 夾取提示
        self.text.put(img, label, (32, y0 + 30), 16, LABEL, weight="regular")
        self.text.put(img, f"{clock // 60}:{clock % 60:02d}", (32, cy + 18), 60, RED if urgent else INK, "lm",
                      "regular")
        cv2.line(img, (cells[0], y0), (cells[0], y1), INK, 2)
        total = int(game.get("total") or len(game.get("objects") or ()) or 0)
        x = cells[0] + 32
        self.text.put(img, "放進籃子", (x, y0 + 30), 16, LABEL, weight="regular")
        score = game.get("score", 0) if game else 0
        self.text.put(img, f"{score} / {total}" if total else "—", (x, cy + 18), 60, INK, "lm", "regular")
        x = cells[0] + cells[1]
        cv2.line(img, (x, y0), (x, y1), INK, 2)
        x += 32
        self.text.put(img, "禮物", (x, y0 + 30), 16, LABEL, weight="regular")
        scored = set(game.get("scored") or ())
        for obj in game.get("objects") or ():
            name = OBJECT_NAMES.get(obj["name"], obj["name"])
            color = tuple(int(v * 255) for v in reversed(obj.get("color") or (0.5, 0.5, 0.5)))
            done = obj["name"] in scored
            cv2.rectangle(img, (x, cy + 4), (x + 26, cy + 30), color, -1)
            cv2.rectangle(img, (x, cy + 4), (x + 26, cy + 30), INK, 2)
            self.text.put(img, name + (" ✓" if done else ""), (x + 38, cy + 17), 26, INK if done else MUTED, "lm",
                          "regular" if done else "light")
            x += 38 + self.text.size(name + " ✓", 26)[0] + 36
        x = sum(cells)
        cv2.line(img, (x, y0), (x, y1), INK, 2)
        hint = self._grab_hint(info)
        self.text.put(img, "夾取提示", (x + 32, y0 + 30), 16, LABEL, weight="regular")
        self.text.put(img, hint or "—", (x + 32, cy + 17), 26 if hint else 22, INK if hint else DISABLED, "lm",
                      "regular" if hint else "light")

    def _result_card(self, img, info):
        """結果畫面：鏡頭畫面中間的大卡片 + 「重新開始（換下一位）」"""
        title, lines, stars = result_text(info.get("result") or {})
        w, h = 760, 420
        x0 = (self.CAMERA_WIDTH - w) // 2
        y0 = (self.HEADER + self.VIDEO_BOTTOM) // 2 - h // 2
        cx = x0 + w // 2
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), PAPER, -1)
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), INK, 3)
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + 10), RED, -1)
        self.text.put(img, title, (cx, y0 + 70), 52, INK, "cm", "regular")
        self.text.put(img, stars, (cx, y0 + 150), 56, RED, "cm", "regular")
        for k, line in enumerate(lines):
            self.text.put(img, line, (cx, y0 + 222 + 40 * k), 28 if k == 0 else 22, INK if k == 0 else MUTED, "cm",
                          "regular" if k == 0 else "light")
        self._flat_button(img, (cx - 210, y0 + h - 86, cx + 210, y0 + h - 30), "重新開始（換下一位）· 空白鍵",
                          ("game", "next"), size=24)
