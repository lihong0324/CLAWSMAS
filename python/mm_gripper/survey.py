# ============================================================
# 問卷 QR code：按 S（手把 PS 鍵）在 CLAWSMAS 視窗正中間蓋上問卷海報，再按一次關掉
#   遊戲結束 SURVEY_DELAY_SEC 秒後自動出現；換下一位 / 重新開始時自動關掉
#   海報：python/data/survey_qr.png（換問卷就換這張圖）
# ============================================================

import os

import cv2
import numpy as np

SURVEY_KEY = "s"
SURVEY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "survey_qr.png")
SURVEY_DELAY_SEC = 3.0      # 遊戲結束後幾秒自動顯示
SURVEY_HEIGHT = 0.86        # 海報佔畫面高度的比例（留一點空間放提示字）
DIM = 0.25                  # 後面的遊戲畫面調暗到 25%


class SurveyOverlay:
    def __init__(self, path=SURVEY_PATH):
        self.path = path
        self.visible = False
        self._img = None
        self._cache = (None, None)      # (畫面大小, 縮放好的海報)

    def toggle(self):
        """回傳切換後是否顯示；圖讀不到回傳 None（不顯示）"""
        if not self.visible and self._load() is None:
            return None
        self.visible = not self.visible
        return self.visible

    def show(self):
        if not self.visible:
            self.toggle()
        return self.visible

    def hide(self):
        self.visible = False

    def _load(self):
        if self._img is None:
            self._img = cv2.imread(self.path, cv2.IMREAD_COLOR)
            if self._img is None:
                print(f"[問卷] 讀不到海報：{os.path.normpath(self.path)}")
        return self._img

    def _scaled(self, h, w):
        if self._cache[0] != (h, w):
            src = self._img
            k = min(h * SURVEY_HEIGHT / src.shape[0], w * 0.95 / src.shape[1])
            size = (max(1, int(src.shape[1] * k)), max(1, int(src.shape[0] * k)))
            self._cache = ((h, w), cv2.resize(src, size, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_NEAREST))
        return self._cache[1]

    def draw(self, img, text=None):
        """把海報蓋在 img 正中間（原地修改並回傳 img）；沒開就原樣回傳"""
        if not self.visible or self._load() is None:
            return img
        h, w = img.shape[:2]
        img[:] = (img.astype(np.float32) * DIM).astype(np.uint8)
        poster = self._scaled(h, w)
        ph, pw = poster.shape[:2]
        x0, y0 = (w - pw) // 2, max(0, (h - ph) // 2 - int(h * 0.03))
        img[y0:y0 + ph, x0:x0 + pw] = poster
        if text is not None:
            text.put(img, "掃描 QR code 填問卷　·　按 S 關閉", (w // 2, min(h - 4, y0 + ph + int(h * 0.04))),
                     max(14, h * 0.03), (235, 235, 235), "cm")
        return img
