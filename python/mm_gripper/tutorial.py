# ============================================================
# 新手教學：一步一步帶著玩一次（純邏輯，不碰相機 / OpenCV，可離線測試）
#
# 每一步看手勢端的離合狀態和 Isaac 端的遙測判斷有沒有做到，做到了自動進下一步；
# 一開始先練前後（手往前推 = 夾爪往裡面走、離自己越遠），玩家最常把前後搞反；
# 做到一半失敗（物體掉了、夾爪移開了）就退回前面的步驟重來。右手夾進籃子之後，再教左手比食指轉視角 / 放大縮小。
# 每次啟動都先教學（手部校正之後），
# 按畫面上的「跳過教學」或 T 跳過；完成 / 跳過之後按空白鍵才開始遊戲。不在教學時按 T = 重新看一次。
# ============================================================

import numpy as np

STEPS = (
    ("把右手放到右邊的圓圈裡", "手臂會開始跟著你的手移動"),
    ("右手往前推（往螢幕的方向）", "夾爪會往裡面走，離你越來越遠"),
    ("右手往後拉（往自己身上）", "夾爪會往外走，回到靠近你的這一邊"),
    ("移動手臂，讓夾爪到物體正上方", "手往左右、上下、前後移動試試看"),
    ("手往下，讓夾爪套住物體", "桌上的圓圈變綠色、物體出現綠框 = 套好了"),
    ("握拳，把物體夾起來", "物體變成橘色框 = 夾住了"),
    ("抬起來，移到籃子上方", "握著拳不要放開"),
    ("手張開，把物體放進籃子", "放進去就得分"),
    ("左手只伸食指，往左右移動", "畫面會轉；食指回到剛比出來的位置就停"),
    ("左手食指往上、往下移動", "往上 = 拉近、往下 = 拉遠"),
)
FWD_STEP = 1            # 往前推
BACK_STEP = 2           # 往後拉
GRAB_STEP = 3           # 移到物體上方（夾起來的第一步；物體掉了退回這裡）
HOLD_STEP = 5           # 握拳夾起來
ARM_STEPS = 8           # 前 8 步是右手（前後 + 夾起來放進籃子），後面是左手（視角）
FB_DIST = 0.08          # 前後步驟：夾爪往前 / 往後走這麼遠 (m) 才算做到
DONE_SEC = 3.0          # 完成畫面顯示多久
LOST_SEC = 0.8          # 條件不見超過這麼久才退回前面的步驟（短暫抖一下不算）
DROP_WAIT_SEC = 3.0     # 張開手之後等多久還沒得分 = 沒放進去
CAM_PUSH = 0.3          # 左手搖桿推超過這麼多才算有在轉 / 縮放
CAM_SEC = 1.0           # 轉 / 縮放累積這麼久就進下一步


class Tutorial:
    def __init__(self):
        self.active = False
        self.step = 0
        self.done_t = None       # 完成的時間（顯示「完成」用）
        self._lost_t = None
        self._score0 = 0
        self._drop_t = None
        self._clutch = False
        self._too_far = False
        self._pointing = False
        self._cam_t = 0.0        # 左手步驟：這一步累積轉 / 縮放了多久
        self._fb = None          # 前後步驟：這一步走到最後面 / 最前面的位置（沿「前」方向，m）
        self._t_prev = None

    def start(self, telem=None):
        self.active, self.step, self.done_t = True, 0, None
        self._lost_t = self._drop_t = self._t_prev = None
        self._cam_t = 0.0
        self._fb = None
        self._score0 = _score(telem) if telem else None     # 還沒連上 Isaac：收到第一份遙測再記

    def stop(self):
        self.active, self.done_t = False, None

    def update(self, clutch, telem, now, too_far=False, cam=None):
        """每一幀呼叫。回傳 True = 這一幀剛完成整個教學（呼叫端存檔「教過了」）
        too_far：手在畫面上太小（ControlOutput.too_far），放手進圓圈的那一步改提示「靠近一點」
        cam：左手 (環繞, 縮放, 有沒有比食指)，ControlOutput.cam_orbit / cam_zoom 和 LeftState.mode"""
        self._too_far = too_far
        dt = 0.0 if self._t_prev is None else min(max(now - self._t_prev, 0.0), 0.2)
        self._t_prev = now
        if self.done_t is not None and now - self.done_t > DONE_SEC:
            self.done_t = None
        if not self.active:
            return False
        self._clutch = clutch
        t = telem or {}
        if telem and (self._score0 is None or _score(t) < self._score0):     # 開始教學時物體歸位、分數歸零
            self._score0 = _score(t)
        if self.step >= ARM_STEPS:
            return self._update_left(cam, dt, now)
        if self.step >= HOLD_STEP and self._score0 is not None and _score(t) > self._score0:       # 動作比較快、一口氣放進去了也算
            self.step, self._cam_t, self._lost_t = ARM_STEPS, 0.0, None                  # 接著教左手
            return False
        if self.step > 0 and not clutch:                     # 手暫時離開畫面：停在這一步，放回圓圈就繼續
            return False
        above = t.get("grab_above") is not None
        ready = t.get("grab_ready") is not None
        held = t.get("attached") is not None or bool((t.get("game") or {}).get("held"))
        step = self.step
        if step == 0:
            self._advance(clutch)
        elif step in (FWD_STEP, BACK_STEP):
            self._advance(self._front_back(t, forward=step == FWD_STEP))
        elif step == GRAB_STEP:
            self._advance(above or ready or held)
        elif step == GRAB_STEP + 1:
            self._advance(ready or held) or self._fallback(above, now, GRAB_STEP)
        elif step == HOLD_STEP:
            self._advance(held) or self._fallback(ready or above, now, GRAB_STEP)
        elif step == HOLD_STEP + 1:
            self._advance(held and _over_basket(t)) or self._fallback(held, now, GRAB_STEP)
        elif step == ARM_STEPS - 1:
            if held or _over_basket(t):
                self._drop_t = None
            elif self._drop_t is None:
                self._drop_t = now
            elif now - self._drop_t > DROP_WAIT_SEC:
                self.step, self._drop_t = GRAB_STEP, None   # 沒放進籃子：重新夾一次
        return False

    def _front_back(self, telem, forward):
        """前後步驟：夾爪沿「前」方向（遙測 yaw_deg，跟著視角轉）從這一步最後面（往前推）/ 最前面（往後拉）
        的位置走了 FB_DIST 就算做到。先往反方向走也可以，從走到最遠的那一點重新算"""
        along = _along_forward(telem)
        if along is None:
            return False
        if self._fb is None:
            self._fb = along
        self._fb = min(self._fb, along) if forward else max(self._fb, along)
        if (along - self._fb if forward else self._fb - along) < FB_DIST:
            return False
        self._fb = along if forward else None        # 往後拉從推到最前面的這一點開始算
        return True

    def _update_left(self, cam, dt, now):
        """左手步驟：比食指往左右（環繞）/ 上下（縮放）推，累積 CAM_SEC 秒就過"""
        orbit, zoom, pointing = cam if cam is not None else (0.0, 0.0, False)
        self._pointing = bool(pointing)
        value = orbit if self.step == ARM_STEPS else zoom
        if pointing and abs(value) > CAM_PUSH:
            self._cam_t += dt
        if self._cam_t < CAM_SEC:
            return False
        self.step, self._cam_t = self.step + 1, 0.0
        if self.step < len(STEPS):
            return False
        self.step = len(STEPS) - 1
        self.active, self.done_t = False, now
        return True

    def _advance(self, ok):
        if ok:
            self.step += 1
            self._lost_t = None
            if self.step == ARM_STEPS - 1:
                self._drop_t = None
        return ok

    def _fallback(self, keep, now, to_step):
        """前一步的條件不見了（夾爪移開、物體掉了）超過 LOST_SEC：退回 to_step"""
        if keep:
            self._lost_t = None
        elif self._lost_t is None:
            self._lost_t = now
        elif now - self._lost_t > LOST_SEC:
            self.step, self._lost_t = to_step, None
        return False

    def view(self):
        """HUD 要畫的內容；None = 不顯示"""
        if self.active:
            title, hint = STEPS[self.step]
            if self.step >= ARM_STEPS:
                if not self._pointing:
                    hint = "左手放到左邊的圓圈，只伸出食指（其他手指握起來）"
            elif self.step > 0 and not self._clutch:
                title, hint = "把右手放回右邊的圓圈", "放回去就從這一步繼續"
            if self._too_far and (self.step == 0 or (self.step < ARM_STEPS and not self._clutch)):
                hint = "手離鏡頭太遠：往鏡頭靠近，直到上面的提示消失"
            return {"index": self.step + 1, "total": len(STEPS), "title": title, "hint": hint, "done": False}
        if self.done_t is not None:
            return {"index": len(STEPS), "total": len(STEPS), "title": "教學完成！",
                    "hint": "做得很好！手臂回到原位，馬上就可以開始遊戲", "done": True}
        return None


def _score(telem):
    return int(((telem or {}).get("game") or {}).get("score") or 0)


def _along_forward(telem):
    """夾爪（TCP）沿「前」方向（遠離鏡頭）的位置 (m)；遙測沒有 tcp / yaw_deg 時 None"""
    tcp, yaw = telem.get("tcp"), telem.get("yaw_deg")
    if tcp is None or yaw is None:
        return None
    a = np.radians(float(yaw))
    return float(tcp[0] * np.cos(a) + tcp[1] * np.sin(a))


def _over_basket(telem):
    """夾爪（TCP）在籃子正上方"""
    game = telem.get("game") or {}
    goal, tcp = game.get("goal"), telem.get("tcp")
    if not goal or tcp is None:
        return False
    gx, gy, half = goal
    return bool(np.all(np.abs(np.asarray(tcp[:2], dtype=float) - (gx, gy)) < half))
