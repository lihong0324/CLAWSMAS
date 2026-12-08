# ============================================================
# 專業模式的參數面板：可以調整的參數、目前的值、存檔（純邏輯，不碰相機 / OpenCV，可離線測試）
#
#   local  手勢端自己的參數（MapperConfig 的欄位）：調了馬上生效
#   isaac  Isaac Sim 端的參數（mm_gripper_isaac_control.py 的 MY_TUNABLE）：每個指令封包帶著 params 送過去，
#          目前的值 / 預設值由遙測回報（Isaac 還沒連線時面板顯示「—」）
#
# 調過的值和目前的畫面模式存在 calib/tuning.json，下次啟動自動套用。
#
# 專業模式右邊一欄有兩頁：參數 / 手臂跳舞（試跳一局結束後的跳舞，看目前跳到哪一段）
# ============================================================

import json
import os
from dataclasses import dataclass

import numpy as np

import game_rules as rules

TUNING_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib", "tuning.json")
MODE_PLAY = "play"      # 遊玩模式：只留玩的時候需要的提示
MODE_PRO = "pro"        # 專業模式：全部的數據 + 參數面板
MODES = (MODE_PLAY, MODE_PRO)
PAGE_PARAMS = "params"
PAGE_DANCE = "dance"
PAGES = ((PAGE_PARAMS, "參數"), (PAGE_DANCE, "手臂跳舞"))


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    where: str          # "local" / "isaac"
    step: float
    lo: float
    hi: float
    scale: float        # 顯示時乘上這個數
    unit: str
    digits: int
    choices: tuple = ()     # 選項型的參數：((值, 顯示文字), ...)，按 − / ＋ 切換
    arm_mode: str = None    # 只在這種手臂控制方式下顯示（None = 都顯示）
    page: str = "params"    # 畫在哪一頁

    def text(self, value):
        if value is None:
            return "—"
        if self.choices:
            return dict(self.choices).get(value, str(value))
        num = f"{value * self.scale:.{self.digits}f}"
        return f"×{num}" if self.unit == "×" else f"{num} {self.unit}".rstrip()


PARAMS = (
    Param("arm_mode", "手臂控制方式", "local", 1, 0, 1, 1.0, "", 0,
          choices=(("rate", "搖桿（越遠越快）"), ("position", "位置（移多少跟多少）"))),
    Param("rate_speed", "搖桿最快速度", "local", 0.01, 0.03, 0.30, 100.0, "cm/s", 0, arm_mode="rate"),
    Param("rate_full_m", "手要推多遠才是最快", "local", 0.01, 0.05, 0.25, 100.0, "cm", 0, arm_mode="rate"),
    Param("rate_deadzone_m", "左右上下緩衝（這範圍內手臂不動）", "local", 0.005, 0.01, 0.08, 100.0, "cm", 1,
          arm_mode="rate"),
    Param("rate_deadzone_depth_m", "前後緩衝（這範圍內手臂不動）", "local", 0.01, 0.02, 0.15, 100.0, "cm", 0,
          arm_mode="rate"),
    Param("gain_xy", "手臂靈敏度（左右上下）", "local", 0.05, 0.2, 2.0, 1.0, "×", 2, arm_mode="position"),
    Param("gain_depth", "手臂靈敏度（前後）", "local", 0.05, 0.2, 2.0, 1.0, "×", 2, arm_mode="position"),
    Param("max_speed", "手臂最快速度", "isaac", 0.05, 0.10, 0.60, 1.0, "m/s", 2),
    Param("assist_radius", "夾取範圍（離夾爪中心）", "isaac", 0.01, 0.04, 0.15, 100.0, "cm", 0),
    Param("assist_overlap", "夾爪要套下去多深", "isaac", 0.005, 0.0, 0.05, 100.0, "cm", 1),
    Param("assist_close", "握多緊才夾", "isaac", 0.05, 0.20, 0.90, 100.0, "%", 0),
    Param("cam_speed", "視角轉動速度（左手）", "isaac", 5.0, 10.0, 150.0, 1.0, "°/s", 0),
    Param("grip_expo", "夾爪曲線（越大，手指小彎越不動）", "local", 0.1, 1.0, 3.0, 1.0, "", 1),
    Param("home_radius", "預設位置圓圈大小", "local", 0.02, 0.08, 0.30, 100.0, "%", 0),
    Param("home_dwell_sec", "圓圈裡要停多久", "local", 0.05, 0.0, 1.0, 1.0, "秒", 2),
    Param("dance_style", "一局結束時表演", "isaac", 1, 0, 2, 1.0, "", 0,
          choices=((0.0, "跳舞"), (1.0, "寫字"), (2.0, "輪流（先跳舞、再寫字）")), page="dance"),
    Param("write_text", "寫什麼字", "isaac", 1, 0, 1, 1.0, "", 0,
          choices=((0.0, "Miis Lab（草寫）"), (1.0, "CLAWSMAS（標題字）")), page="dance"),
)
BY_KEY = {p.key: p for p in PARAMS}


def dance_view(telem):
    """手臂跳舞頁要畫的東西（看 Isaac 遙測的 dance）：
    state = "off"（Isaac 沒連線）/ "idle" / "test"（試跳中）/ "round"（一局結束後自己在跳）；style = "dance" / "write"；
    跳舞：move = 目前第幾段、move_t / move_sec = 這一段跳了幾秒 / 一段幾秒、loop_t / loop_sec = 這一輪跳了幾秒 / 一輪幾秒；
    寫字：text、letter = 正在寫第幾個字、done = 寫完了（等一下再重寫）、progress = 0~1"""
    seg = rules.DANCE_LOOP_SEC / len(rules.DANCE_MOVES)
    view = {"state": "off" if telem is None else "idle", "style": None, "move": None, "move_t": 0.0, "move_sec": seg,
            "loop_t": 0.0, "loop_sec": rules.DANCE_LOOP_SEC, "moves": rules.DANCE_MOVES}
    d = (telem or {}).get("dance")
    if d:
        t = float(d.get("t", 0.0))
        view.update(state="test" if d.get("test") else "round", style=d.get("style", "dance"))
        if view["style"] == "write":
            view.update(text=d.get("text", ""), letter=d.get("letter"), done=bool(d.get("done")),
                        progress=float(d.get("progress") or 0.0))
        else:
            view["move"], view["move_t"] = rules.dance_move(t)
            view["loop_t"] = t % rules.DANCE_LOOP_SEC
    return view


class Tuning:
    def __init__(self, path=TUNING_PATH):
        self.path = path
        self.mode = MODE_PLAY
        self.page = PAGE_PARAMS         # 專業模式右邊一欄目前在哪一頁（不存檔，每次從參數頁開始）
        self.values = {}                # 調過的參數 key -> 值（沒調過的不在裡面）
        self.load()

    # ---- 存檔 ----
    def load(self):
        if not self.path or not os.path.isfile(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("mode") in MODES:
                self.mode = data["mode"]
            for key, val in (data.get("params") or {}).items():
                p = BY_KEY.get(key)
                if p is not None and p.choices:
                    if val in dict(p.choices):
                        self.values[key] = val
                elif p is not None:
                    self.values[key] = self._clamp(p, float(val))
        except (OSError, ValueError, TypeError, AttributeError) as e:
            print(f"[參數] 讀取 {self.path} 失敗（{e}），使用預設值")

    def save(self):
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump({"mode": self.mode, "params": self.values}, f, indent=2, ensure_ascii=False)
        except OSError as e:
            print(f"[參數] 存檔失敗（{e}）")

    @staticmethod
    def _clamp(p, value):
        steps = round((float(np.clip(value, p.lo, p.hi)) - p.lo) / p.step)      # 對齊到 step 的格子上
        return round(float(np.clip(p.lo + steps * p.step, p.lo, p.hi)), 6)

    # ---- 模式 ----
    def set_mode(self, mode):
        if mode in MODES and mode != self.mode:
            self.mode = mode
            self.save()

    def set_page(self, page):
        if page in dict(PAGES):
            self.page = page

    def toggle_mode(self):
        self.set_mode(MODE_PRO if self.mode == MODE_PLAY else MODE_PLAY)
        return self.mode

    # ---- 參數 ----
    def apply_local(self, cfg):
        """啟動時把存檔裡的手勢端參數套到 MapperConfig"""
        for key, val in self.values.items():
            if BY_KEY[key].where == "local":
                setattr(cfg, key, val)

    def isaac_params(self):
        """要隨指令封包送給 Isaac 的參數（只有調過的）"""
        return {k: v for k, v in self.values.items() if BY_KEY[k].where == "isaac"}

    def value(self, key, cfg, telem=None):
        """目前實際生效的值；Isaac 端的參數在還沒連線、也沒調過時回傳 None"""
        p = BY_KEY[key]
        if p.where == "local":
            v = getattr(cfg, key)
            return v if p.choices else float(v)
        reported = ((telem or {}).get("params") or {}).get(key)
        return float(reported) if reported is not None else self.values.get(key)

    def _apply(self, key, value, cfg, mapper):
        p = BY_KEY[key]
        self.values[key] = value
        if p.where != "local":
            return
        if key in ("gain_xy", "gain_depth") and mapper is not None:
            mapper.set_gain(**{key: value})             # 會重新定錨，手臂不會跳
        else:
            setattr(cfg, key, value)
            if key == "arm_mode" and mapper is not None:
                mapper.reanchor()                       # 換控制方式：從手現在的位置重新起算

    def adjust(self, key, direction, cfg, mapper=None, telem=None):
        """direction = +1 / -1：調一格。回傳新的值（不能調時回傳 None）"""
        p = BY_KEY[key]
        cur = self.value(key, cfg, telem)
        if cur is None:
            return None
        if p.choices:                               # 選項：循環切換
            opts = [v for v, _ in p.choices]
            new = opts[(opts.index(cur) + direction) % len(opts)] if cur in opts else opts[0]
        else:
            new = self._clamp(p, cur + direction * p.step)
        self._apply(key, new, cfg, mapper)
        self.save()
        return new

    def sync_local(self, cfg):
        """別的地方改了手勢端參數（按 - / = 調倍率）：記下來一起存檔"""
        for p in PARAMS:
            if p.where == "local" and (p.key in self.values or p.key in ("gain_xy", "gain_depth")):
                v = getattr(cfg, p.key)
                self.values[p.key] = v if p.choices else float(v)
        self.save()

    def reset(self, cfg, default_cfg, mapper=None, telem=None):
        """全部恢復預設值。Isaac 端的預設值由遙測提供；沒連線就只是不再送（Isaac 重開後恢復）"""
        isaac_defaults = (telem or {}).get("param_defaults") or {}
        self.values = {}
        for p in PARAMS:
            if p.where == "local":
                v = getattr(default_cfg, p.key)
                self._apply(p.key, v if p.choices else float(v), cfg, mapper)
            elif p.key in isaac_defaults:
                self.values[p.key] = float(isaac_defaults[p.key])
        self.save()

    def default(self, key, default_cfg=None, telem=None):
        """預設值：手勢端看 MapperConfig()，Isaac 端看遙測回報的 param_defaults；不知道就回傳 None"""
        p = BY_KEY[key]
        if p.where == "local":
            return None if default_cfg is None else getattr(default_cfg, key)
        d = ((telem or {}).get("param_defaults") or {}).get(key)
        return None if d is None else float(d)

    def rows(self, cfg, telem=None, default_cfg=None, page="params"):
        """參數面板要畫的每一列：(key, 標題, 顯示的值, 能不能調, 預設值的文字或 None)
        最後一欄只有「跟預設值不一樣」時才有值：存檔裡調過的值會一直蓋掉程式的預設值，
        程式改了預設值也不會生效，面板上標出來才看得到（例如夾爪曲線存成 2.0，夾取門檻跟著變嚴）"""
        out = []
        for p in PARAMS:
            if p.page != page:
                continue
            if p.arm_mode is not None and p.arm_mode != getattr(cfg, "arm_mode", None):
                continue                            # 另一種手臂控制方式的參數：先不顯示
            v = self.value(p.key, cfg, telem)
            d = self.default(p.key, default_cfg, telem)
            changed = v is not None and d is not None and (v != d if p.choices else abs(float(v) - float(d)) > 1e-6)
            out.append((p.key, p.label, p.text(v), v is not None, p.text(d) if changed else None))
        return out
