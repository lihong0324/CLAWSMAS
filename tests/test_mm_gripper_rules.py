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
sfx = _load("mm_gripper_sound_fx", "sound_fx.py")

GOAL = {"center": np.array([0.42, -0.28]), "half": 0.11, "wall": 0.012, "height": 0.06}
TZ = 0.12
CUBE = {"name": "cube", "shape": "box", "size": (0.081, 0.081, 0.081)}


# ------------------------------------------------------------
# 籃子
# ------------------------------------------------------------
def test_in_basket_counts_any_height_above_the_basket_but_nothing_outside():
    s = CUBE["size"][2]
    assert rules.in_basket((0.42, -0.28, TZ + s / 2), GOAL)                       # 平放在籃子裡
    assert rules.in_basket((0.50, -0.20, TZ + s / 2 + 0.03), GOAL)                # 斜靠著牆
    assert rules.in_basket((0.42, -0.28, TZ + 2.5 * s), GOAL)                     # 3 個疊起來的第三個
    assert not rules.in_basket((0.55, -0.28, TZ + s / 2), GOAL)                   # 籃子前面（靠近鏡頭）
    assert not rules.in_basket((0.26, -0.28, 0.04), GOAL)                         # 掉到籃子後面的地上
    assert not rules.in_basket((0.42, -0.45, 0.04), GOAL)                         # 掉到籃子左邊的地上
    assert not rules.in_basket((0.30, -0.28, TZ + 0.06), GOAL)                    # 卡在後牆上
    assert not rules.in_basket((0.42, -0.05, TZ), GOAL)                           # 籃子右邊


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
# 一局遊戲：計時、籃子計分
# ------------------------------------------------------------
def _settle(game, i, seconds, settled_in=True, inside=True, dt=0.1):
    events = []
    for _ in range(int(round(seconds / dt))):
        events.append(rules.update_basket(game, i, settled_in, inside, dt, 0.5, 0.5))
    return [e for e in events if e]


def test_object_in_basket_stays_scored_until_taken_out():
    g = rules.new_game()
    assert _settle(g, 0, 0.3) == [] and g["scored"] == set()          # 還沒靜止夠久
    assert _settle(g, 0, 0.3) == ["in"] and g["scored"] == {0}
    assert _settle(g, 0, 5.0) == [] and g["scored"] == {0}            # 放著不動：一直算，不會重置
    assert _settle(g, 0, 0.3, settled_in=False, inside=True) == []    # 被碰到在晃、還在籃子裡：還是算
    assert _settle(g, 0, 0.3, settled_in=False, inside=False) == []   # 夾出來一下下不算
    assert _settle(g, 0, 0.3, settled_in=False, inside=False) == ["out"] and g["scored"] == set()


def test_round_ends_when_time_is_up():
    g = rules.new_game(rules.GAME_PLAYING, duration=60.0)
    _settle(g, 1, 1.0)
    for _ in range(599):
        assert rules.round_step(g, 0.1, 3) is None
    assert rules.round_step(g, 0.1, 3) == "time"
    assert g["state"] == rules.GAME_FINISHED
    assert g["result"] == {"reason": "time", "score": 1, "total": 3, "time_used": 60.0}
    assert rules.round_step(g, 0.1, 3) is None and g["elapsed"] == 60.0     # 結束後不再計時


def test_round_ends_early_when_all_objects_are_in():
    g = rules.new_game(rules.GAME_PLAYING, duration=60.0)
    for i in range(3):
        _settle(g, i, 1.0)
        rules.round_step(g, 1.0, 3)
    assert g["state"] == rules.GAME_FINISHED and g["result"]["reason"] == "all"
    assert g["result"]["score"] == 3 and g["result"]["time_used"] == 3.0


def test_practice_counts_score_without_timer():
    g = rules.new_game()
    _settle(g, 0, 1.0)
    assert rules.round_step(g, 100.0, 1) is None
    assert g["state"] == rules.GAME_PRACTICE and g["elapsed"] == 0.0 and g["scored"] == {0}


# ------------------------------------------------------------
# 音效
# ------------------------------------------------------------
def _game_telem(state="playing", score=0, left=60.0, attached=None):
    return {"attached": attached, "game": {"state": state, "score": score, "time_left": left, "held": None}}


def test_sound_cues_follow_the_game():
    c = sfx.GameCues()
    assert c.update(_game_telem("practice")) == []
    assert c.update(_game_telem("playing")) == ["start"]
    assert c.update(_game_telem(attached="cube", left=50.0)) == ["grab"]
    assert c.update(_game_telem(attached="cube", left=49.0)) == []                   # 一直夾著不重播
    assert c.update(_game_telem(score=1, left=48.0)) == ["score"]
    ticks = [c.update(_game_telem(score=1, left=t / 10)) for t in range(105, 0, -5)]
    flat = [x for cue in ticks for x in cue]
    assert flat.count("tick") == 7 and flat.count("tick_hi") == 3                   # 10~4 秒 tick、3~1 秒 tick_hi
    assert c.update(_game_telem("finished", score=1, left=0.0)) == ["finish"]
    assert c.update(_game_telem("practice", score=0)) == []                          # 換人歸零：不播
    assert c.update(None) == [] and c.update(_game_telem("playing", score=0)) == []  # 斷線後重新連上：不誤播


def test_sounds_are_synthesized(tmp_path):
    paths = sfx.build_sounds(str(tmp_path))
    assert set(paths) == {"music", *sfx.EFFECTS}
    import wave
    with wave.open(paths["music"]) as f:
        assert abs(f.getnframes() / f.getframerate() - 24.0) < 0.01                  # 16 小節、160 BPM
    loop = sfx.music_loop()
    assert np.isfinite(loop).all() and abs(loop[0]) < 1e-6 and abs(loop[-1]) < 1e-6  # 頭尾淡出，循環不爆音


# ------------------------------------------------------------
# 新手教學
# ------------------------------------------------------------
def _telem(above=None, ready=None, attached=None, tcp=(0.5, 0.0, 0.3), score=0):
    return {"grab_above": above, "grab_ready": ready, "attached": attached, "tcp": list(tcp),
            "game": {"score": score, "held": attached, "goal": [0.42, -0.28, 0.11]}}


OVER_BASKET = (0.42, -0.28, 0.32)


def _push_left(t, now, cam, sec=1.2):
    """左手比食指推著 sec 秒（每 0.1 秒一幀）；回傳 (最後的時間, 有沒有完成教學)"""
    done = False
    for _ in range(int(sec / 0.1)):
        now += 0.1
        done = t.update(False, _telem(score=1), now, cam=cam) or done
    return now, done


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
    assert not t.update(True, _telem(tcp=OVER_BASKET, score=1), now + 0.6)         # 放進去得分 -> 接著教左手
    assert t.step == tut.ARM_STEPS and t.view()["total"] == len(tut.STEPS) == 8
    now += 0.6
    now, done = _push_left(t, now, (0.0, 0.0, False))                              # 右手放開、左手還沒比食指：不動
    assert not done and t.step == tut.ARM_STEPS and "食指" in t.view()["hint"]
    now, done = _push_left(t, now, (0.0, 0.8, True))                               # 這一步要左右，上下不算
    assert not done and t.step == tut.ARM_STEPS
    now, done = _push_left(t, now, (-0.6, 0.0, True))
    assert not done and t.step == tut.ARM_STEPS + 1 and t.view()["title"].startswith("左手食指往上")
    now, done = _push_left(t, now, (0.0, 0.5, True))
    assert done and not t.active and t.view()["done"]
    t.update(True, _telem(), now + tut.DONE_SEC + 0.1)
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
    assert not t.update(True, _telem(score=4), 0.5)                                # 還在第 5 步就放進去了
    assert t.step == tut.ARM_STEPS                                                 # -> 直接教左手


def test_tutorial_baseline_follows_game_reset():
    t = tut.Tutorial()
    t.start(_telem(score=2))                                                       # 開始時 Isaac 還是上一局的分數
    t.update(True, _telem(score=0), 0.0)                                           # 物體歸位、分數歸零
    for telem in (_telem(above="cube"), _telem(ready="cube"), _telem(attached="cube")):
        t.update(True, telem, 0.1)
    t.update(True, _telem(score=1), 0.2)                                           # 放進一個就換左手
    assert t.step == tut.ARM_STEPS


def test_tutorial_started_before_isaac_connects_uses_first_score():
    t = tut.Tutorial()
    t.start(None)                                                                  # 啟動時 Isaac 還沒連上
    for telem in (_telem(score=3), _telem(above="cube", score=3), _telem(ready="cube", score=3),
                  _telem(attached="cube", score=3)):
        assert not t.update(True, telem, 0.0)                                      # 上一場留下的 3 分不算完成
    assert t.step == 4
    t.update(True, _telem(score=4), 0.5)
    assert t.step == tut.ARM_STEPS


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
