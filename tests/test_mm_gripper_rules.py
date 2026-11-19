# 離線測試 python/mm_gripper 的 Isaac 端遊戲規則（game_rules.py）、新手教學（tutorial.py）、參數面板的預設值標記
#   python -m pytest tests/test_mm_gripper_rules.py -q
# 不需要 Isaac Sim：game_rules 只用 numpy，Isaac 端（mm_gripper_isaac_control.py）import 它
import importlib.util
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MY_DIR = os.path.join(ROOT, "python", "mm_gripper")


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(MY_DIR, filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rules = _load("mm_gripper_game_rules", "game_rules.py")
tut = _load("mm_gripper_tutorial", "tutorial.py")
tuning = _load("mm_gripper_tuning_rules", "tuning.py")

GOAL = {"center": np.array([0.42, -0.28]), "half": 0.11, "wall": 0.012, "height": 0.06}
TZ = 0.12
CUBE = {"name": "cube", "shape": "box", "size": (0.081, 0.081, 0.081)}


# ------------------------------------------------------------
# 籃子
# ------------------------------------------------------------
def test_in_basket_counts_inside_and_below_rim_only():
    s = CUBE["size"][2]
    assert rules.in_basket((0.42, -0.28, TZ + s / 2), s, GOAL, TZ)                 # 平放在籃子裡
    assert rules.in_basket((0.50, -0.20, TZ + s / 2 + 0.03), s, GOAL, TZ)          # 斜靠著牆（底部還在牆內）
    assert not rules.in_basket((0.42, -0.28, TZ + 0.20), s, GOAL, TZ)              # 夾著停在籃子上方
    assert not rules.in_basket((0.55, -0.28, TZ + s / 2), s, GOAL, TZ)             # 籃子外面


def test_near_basket_keeps_spawns_off_the_walls():
    r = rules.footprint_radius({"shape": "box", "size": (0.054, 0.144, 0.054)})
    assert r == pytest.approx(np.hypot(0.027, 0.072))
    assert rules.near_basket((0.42, -0.28), r, GOAL)                               # 正中間
    assert rules.near_basket((0.42, -0.10), r, GOAL)                               # 長條壓到牆
    assert not rules.near_basket((0.42, 0.05), r, GOAL)
    assert rules.footprint_radius({"shape": "cylinder", "size": (0.081, 0.081, 0.099)}) == pytest.approx(0.0405)


# ------------------------------------------------------------
# 靠近減速
# ------------------------------------------------------------
OBS = [(np.array([0.48, 0.06]), 0.057, TZ + 0.081)]          # 方塊：外接圓半徑、頂面
TIP, FR = 0.05, 0.075


def _clr(p):
    return rules.clearance(np.asarray(p, dtype=float), TIP, FR, OBS, TZ)


def test_clearance_measures_fingertips_to_object_and_table():
    high = _clr((0.48, 0.06, 0.40))
    assert high == pytest.approx(0.40 - TIP - (TZ + 0.081))                       # 正上方：指尖到頂面
    assert _clr((0.48, 0.06, TZ + 0.081 + TIP - 0.02)) < 0                         # 套下去了：負的
    side = _clr((0.48, 0.06 + 0.057 + FR + 0.05, TZ + 0.06))                       # 旁邊 5 cm、比頂面低
    assert side == pytest.approx(min(0.05, TZ + 0.06 - TIP - TZ), abs=1e-6)        # 跟桌面比較近
    assert _clr((0.70, -0.30, 0.30)) == pytest.approx(0.30 - TIP - TZ)             # 附近沒有物體：只看桌面


def test_approach_scale_only_slows_when_closing_in():
    near, far, lo = 0.015, 0.08, 0.4
    assert rules.approach_scale(0.20, 0.19, near, far, lo) == 1.0                  # 還很遠
    assert rules.approach_scale(0.05, 0.045, near, far, lo) == pytest.approx(lo + (1 - lo) * (0.03 / 0.065))
    assert rules.approach_scale(0.01, 0.005, near, far, lo) == lo                  # 貼很近：最慢
    assert rules.approach_scale(0.01, 0.02, near, far, lo) == 1.0                  # 往外離開：全速
    # 夾爪在方塊正上方往下壓：越接近頂面越慢
    p = np.array([0.48, 0.06, TZ + 0.081 + TIP + 0.03])
    s = rules.approach_scale(_clr(p), _clr(p + [0, 0, -0.005]), near, far, lo)
    assert lo < s < 1.0
    assert rules.approach_scale(_clr(p), _clr(p + [0, 0, 0.005]), near, far, lo) == 1.0


# ------------------------------------------------------------
# 物體外框
# ------------------------------------------------------------
def test_outline_states_ready_and_held():
    assert rules.outline_states(3, None, None) == ["idle"] * 3
    assert rules.outline_states(3, None, 1) == ["idle", "ready", "idle"]          # 對準：綠框
    assert rules.outline_states(3, 2, 0) == ["ready", "idle", "held"]             # 夾著：琥珀色框
    assert rules.outline_states(3, 1, 1) == ["idle", "held", "idle"]              # 同一個：夾著優先


# ------------------------------------------------------------
# 新手教學
# ------------------------------------------------------------
def _telem(above=None, ready=None, attached=None, tcp=(0.5, 0.0, 0.3), score=0):
    return {"grab_above": above, "grab_ready": ready, "attached": attached, "tcp": list(tcp),
            "game": {"score": score, "held": attached, "goal": [0.42, -0.28, 0.11]}}


OVER_BASKET = (0.42, -0.28, 0.32)


def test_tutorial_walks_through_all_steps():
    t, now = tut.Tutorial(), 0.0
    t.start(_telem())
    seq = [(False, _telem()), (True, _telem()), (True, _telem(above="cube")), (True, _telem(ready="cube")),
           (True, _telem(attached="cube")), (True, _telem(attached="cube", tcp=OVER_BASKET))]
    for (clutch, telem), want in zip(seq, (0, 1, 2, 3, 4, 5)):
        assert not t.update(clutch, telem, now)
        assert t.step == want and t.view()["index"] == want + 1
        now += 0.1
    assert t.step == 5 and t.view()["title"].startswith("手張開")
    assert not t.update(True, _telem(tcp=OVER_BASKET), now)
    assert t.update(True, _telem(tcp=OVER_BASKET, score=1), now + 0.6)             # 放進去得分 -> 完成
    assert not t.active and t.view()["done"]
    t.update(True, _telem(), now + 0.6 + tut.DONE_SEC + 0.1)
    assert t.view() is None                                                        # 完成畫面顯示一下就收起來


def test_tutorial_falls_back_when_object_is_dropped():
    t = tut.Tutorial()
    t.start(_telem())
    for telem in (_telem(), _telem(above="cube"), _telem(ready="cube"), _telem(attached="cube")):
        t.update(True, telem, 0.0)
    assert t.step == 4
    t.update(True, _telem(), 1.0)                                                  # 物體掉了
    assert t.step == 4                                                             # 抖一下不算
    t.update(True, _telem(), 1.0 + tut.LOST_SEC + 0.1)
    assert t.step == 1                                                             # 退回「移到物體上方」


def test_tutorial_pauses_when_hand_leaves_frame():
    t = tut.Tutorial()
    t.start(_telem())
    for telem in (_telem(), _telem(above="cube"), _telem(ready="cube")):
        t.update(True, telem, 0.0)
    assert t.step == 3
    t.update(False, _telem(), 5.0)                                                 # 手移出畫面
    assert t.step == 3 and t.view()["title"] == "把右手放回右邊的圓圈"
    t.update(True, _telem(attached="cube"), 6.0)                                   # 放回來：從這一步繼續
    assert t.step == 4


def test_tutorial_quick_drop_still_completes():
    t = tut.Tutorial()
    t.start(_telem(score=3))
    for telem in (_telem(score=3), _telem(above="cube", score=3), _telem(ready="cube", score=3),
                  _telem(attached="cube", score=3)):
        t.update(True, telem, 0.0)
    assert t.update(True, _telem(score=4), 0.5)                                    # 還在第 5 步就放進去了


def test_tutorial_started_before_isaac_connects_uses_first_score():
    t = tut.Tutorial()
    t.start(None)                                                                  # 啟動時 Isaac 還沒連上
    for telem in (_telem(score=3), _telem(above="cube", score=3), _telem(ready="cube", score=3),
                  _telem(attached="cube", score=3)):
        assert not t.update(True, telem, 0.0)                                      # 上一場留下的 3 分不算完成
    assert t.step == 4
    assert t.update(True, _telem(score=4), 0.5)


# ------------------------------------------------------------
# 參數面板：跟預設值不一樣的要標出來
# ------------------------------------------------------------
class _Cfg:
    arm_mode = "rate"
    rate_speed = 0.15
    rate_full_m = 0.12
    rate_deadzone_depth_m = 0.07
    gain_xy = gain_depth = 0.7
    grip_expo = 1.6
    home_radius = 0.16
    home_dwell_sec = 0.25


def test_param_rows_mark_values_that_differ_from_default():
    t, cfg, default = tuning.Tuning(path=None), _Cfg(), _Cfg()
    cfg.grip_expo = 2.0
    telem = {"params": {"max_speed": 0.35, "assist_radius": 0.09},
             "param_defaults": {"max_speed": 0.30, "assist_radius": 0.09}}
    rows = {k: d for k, _, _, _, d in t.rows(cfg, telem, default)}
    assert rows["grip_expo"] == "1.6" and rows["max_speed"] == "0.30 m/s"          # 改過：顯示預設值
    assert rows["rate_speed"] is None and rows["assist_radius"] is None            # 沒改
    assert rows["assist_close"] is None                                            # 不知道預設值：不標
    rows = {k: d for k, _, _, _, d in t.rows(cfg, telem)}                          # 沒給預設設定：手勢端不標，
    assert rows["grip_expo"] is None and rows["max_speed"] == "0.30 m/s"          # Isaac 端照遙測的預設值標
