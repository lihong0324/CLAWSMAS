# 離線測試 python/mm_gripper 的 Isaac 端遊戲規則（game_rules.py）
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
