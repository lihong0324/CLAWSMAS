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
if MY_DIR not in sys.path:
    sys.path.append(MY_DIR)                        # tuning 內部 import game_rules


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
def _telem(above=None, ready=None, attached=None, tcp=(0.5, 0.0, 0.3), score=0, yaw=180.0):
    """yaw = 180：預設視角，「前」（遠離鏡頭）= 世界 -x"""
    return {"grab_above": above, "grab_ready": ready, "attached": attached, "tcp": list(tcp), "yaw_deg": yaw,
            "game": {"score": score, "held": attached, "goal": [0.42, -0.28, 0.11]}}


def _past_front_back(t, now=0.0, score=0):
    """走完前後兩步：往前推（-x）9 cm、再往後拉回來"""
    for x in (0.5, 0.5, 0.41, 0.5):
        t.update(True, _telem(tcp=(x, 0.0, 0.3), score=score), now)
    assert t.step == tut.GRAB_STEP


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
    seq = [(False, _telem()), (True, _telem()),
           (True, _telem(tcp=(0.50, 0.0, 0.3))), (True, _telem(tcp=(0.41, 0.0, 0.3))),   # 往前推 9 cm
           (True, _telem(tcp=(0.50, 0.0, 0.3))),                                          # 往後拉 9 cm
           (True, _telem(above="cube")), (True, _telem(ready="cube")),
           (True, _telem(attached="cube")), (True, _telem(attached="cube", tcp=OVER_BASKET))]
    for (clutch, telem), want in zip(seq, (0, 1, 1, 2, 3, 4, 5, 6, 7)):
        assert not t.update(clutch, telem, now)
        assert t.step == want and t.view()["index"] == want + 1
        now += 0.1
    assert t.step == 7 and t.view()["title"].startswith("手張開")
    assert not t.update(True, _telem(tcp=OVER_BASKET), now)
    assert not t.update(True, _telem(tcp=OVER_BASKET, score=1), now + 0.6)         # 放進去得分 -> 接著教左手
    assert t.step == tut.ARM_STEPS and t.view()["total"] == len(tut.STEPS) == 10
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
    _past_front_back(t)
    for telem in (_telem(above="cube"), _telem(ready="cube"), _telem(attached="cube")):
        t.update(True, telem, 0.0)
    assert t.step == 6
    t.update(True, _telem(), 1.0)                                                  # 物體掉了
    assert t.step == 6                                                             # 抖一下不算
    t.update(True, _telem(), 1.0 + tut.LOST_SEC + 0.1)
    assert t.step == tut.GRAB_STEP                                                 # 退回「移到物體上方」


def test_tutorial_pauses_when_hand_leaves_frame():
    t = tut.Tutorial()
    t.start(_telem())
    _past_front_back(t)
    for telem in (_telem(above="cube"), _telem(ready="cube")):
        t.update(True, telem, 0.0)
    assert t.step == 5
    t.update(False, _telem(), 5.0)                                                 # 手移出畫面
    assert t.step == 5 and t.view()["title"] == "把右手放回右邊的圓圈"
    t.update(True, _telem(attached="cube"), 6.0)                                   # 放回來：從這一步繼續
    assert t.step == 6


def test_tutorial_quick_drop_still_completes():
    t = tut.Tutorial()
    t.start(_telem(score=3))
    t.update(True, _telem(score=3), 0.0)
    _past_front_back(t, score=3)
    for telem in (_telem(above="cube", score=3), _telem(ready="cube", score=3), _telem(attached="cube", score=3)):
        t.update(True, telem, 0.0)
    assert not t.update(True, _telem(score=4), 0.5)                                # 還在「抬起來」那一步就放進去了
    assert t.step == tut.ARM_STEPS                                                 # -> 直接教左手


def test_tutorial_baseline_follows_game_reset():
    t = tut.Tutorial()
    t.start(_telem(score=2))                                                       # 開始時 Isaac 還是上一局的分數
    t.update(True, _telem(score=0), 0.0)                                           # 物體歸位、分數歸零
    _past_front_back(t)
    for telem in (_telem(above="cube"), _telem(ready="cube"), _telem(attached="cube")):
        t.update(True, telem, 0.1)
    t.update(True, _telem(score=1), 0.2)                                           # 放進一個就換左手
    assert t.step == tut.ARM_STEPS


def test_tutorial_started_before_isaac_connects_uses_first_score():
    t = tut.Tutorial()
    t.start(None)                                                                  # 啟動時 Isaac 還沒連上
    assert not t.update(True, _telem(score=3), 0.0)
    _past_front_back(t, score=3)
    for telem in (_telem(above="cube", score=3), _telem(ready="cube", score=3), _telem(attached="cube", score=3)):
        assert not t.update(True, telem, 0.0)                                      # 上一場留下的 3 分不算完成
    assert t.step == tut.HOLD_STEP + 1
    t.update(True, _telem(score=4), 0.5)
    assert t.step == tut.ARM_STEPS


# ------------------------------------------------------------
# 參數面板：跟預設值不一樣的要標出來
# ------------------------------------------------------------
class _Cfg:
    arm_mode = "rate"
    rate_speed = 0.15
    rate_full_m = 0.12
    rate_deadzone_m = 0.035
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


# ---- 一局結束：手臂跳舞 ----
def test_dance_starts_still_is_smooth_and_loops():
    off, twist, grip = rules.dance_pose(0.0)
    assert np.allclose(off, 0.0) and twist == 0.0 and grip == 0.0          # 從停住的地方平順開始
    dt = 1 / 120
    ts = np.arange(0.0, 2 * rules.DANCE_LOOP_SEC + dt / 2, dt)
    poses = [rules.dance_pose(t) for t in ts]
    p = np.array([q[0] for q in poses])
    v = np.diff(p, axis=0) / dt
    assert np.linalg.norm(v, axis=1).max() < 0.4                          # 手臂跟得上（IK 上限 0.6 m/s）
    assert np.abs(np.diff(v, axis=0)).max() < 0.02                        # 速度沒有跳（兩段交接也接得上）
    assert np.abs(np.diff([q[1] for q in poses])).max() / dt < 70         # 手腕最快 70°/s
    assert p[:, 2].min() >= 0.0 and p[:, 2].max() <= rules.DANCE_BOB + 1e-9    # 只往上，不會壓低碰到東西
    assert np.abs(p[:, 1]).max() == pytest.approx(rules.DANCE_SWAY, abs=1e-3)
    grips = [q[2] for q in poses]
    assert max(grips) == pytest.approx(rules.DANCE_CLAP, abs=1e-3) and min(grips) == 0.0
    for t in (1.3, 7.7, 12.2):
        a, b = rules.dance_pose(t), rules.dance_pose(t + rules.DANCE_LOOP_SEC)
        assert np.allclose(a[0], b[0]) and a[1:] == pytest.approx(b[1:])


def test_smoothstep_clamps():
    assert rules.smoothstep(-1) == 0.0 and rules.smoothstep(2) == 1.0 and rules.smoothstep(0.5) == 0.5


def test_dance_move_names_the_current_step():
    assert rules.dance_move(0.0) == (0, 0.0)
    assert rules.dance_move(9.5) == (1, pytest.approx(1.5))
    assert rules.dance_move(rules.DANCE_LOOP_SEC + 2.0) == (0, pytest.approx(2.0))


def test_pro_dance_page_view_and_page_switch():
    t = tuning.Tuning(path=None)
    assert t.page == tuning.PAGE_PARAMS
    t.set_page(tuning.PAGE_DANCE)
    assert t.page == tuning.PAGE_DANCE
    t.set_page("nope")                                                  # 沒有這一頁：不變
    assert t.page == tuning.PAGE_DANCE
    assert tuning.dance_view(None)["state"] == "off"                    # Isaac 沒連線
    idle = tuning.dance_view({"game": {}})
    assert idle["state"] == "idle" and idle["move"] is None
    test = tuning.dance_view({"dance": {"t": 21.0, "test": True}})       # 第二輪的第 5 秒
    assert test["state"] == "test" and test["move"] == 0 and test["loop_t"] == pytest.approx(5.0)
    assert tuning.dance_view({"dance": {"t": 9.0, "test": False}})["state"] == "round"


# ---- 手臂寫字 ----
aw = _load("mm_gripper_arm_writing", "arm_writing.py")


def test_writing_glyphs_cover_miis_lab_centered():
    strokes = aw.layout("Miis Lab", 0.5, 0.05, 0.3, 0.12)
    assert {i for i, _ in strokes} == {0, 1, 2, 3, 5, 6, 7}             # 空白沒有筆畫
    pts = np.vstack([p for _, p in strokes])
    assert np.allclose(pts[:, 0], 0.5)                                  # 都在同一個平面上
    assert 0.5 * (pts[:, 1].min() + pts[:, 1].max()) == pytest.approx(0.05)         # 左右置中
    assert np.ptp(pts[:, 1]) == pytest.approx(aw.text_width("Miis Lab") * 0.12)
    assert pts[:, 2].min() == pytest.approx(0.3, abs=0.002) and pts[:, 2].max() < 0.3 + 1.1 * 0.12
    for _, p in strokes:                                                # 曲線取樣夠密：寫起來是平滑的線
        assert np.linalg.norm(np.diff(p, axis=0), axis=1).max() < 0.05 * 0.12


def test_writing_letters_join_up():
    """連筆：小寫字的最後一點 = 下一個字的第一點（中間不用提筆）"""
    strokes = aw.layout("Miis Lab", 0, 0, 0, 1.0)
    by_letter = {}
    for i, p in strokes:
        by_letter.setdefault(i, []).append(p)
    for i, j in ((0, 1), (1, 2), (2, 3), (5, 6), (6, 7)):
        assert np.allclose(by_letter[i][0][-1], by_letter[j][0][0])


def test_writing_plan_lifts_first_pen_only_on_strokes_and_ends_at_rest():
    start, rest = np.array([0.6, 0.36, 0.16]), np.array([0.3, 0.42, 0.47])
    plan = aw.WritingPlan("Miis Lab", start, 0.52, 0.0, 0.37, 0.115, speed=0.15, rest=rest)
    dt = 1 / 120
    ts = np.arange(0.0, plan.total + 0.5, dt)
    poses = [plan.pose(t) for t in ts]
    p = np.array([q[0] for q in poses])
    assert np.allclose(p[0], start) and np.allclose(p[-1], rest) and poses[-1][4]     # 寫完停在 rest
    assert p[0:40, 2].max() > start[2] and np.ptp(p[0:40, :2], axis=0).max() < 1e-3   # 先只往上抬，不水平移動
    v = np.linalg.norm(np.diff(p, axis=0), axis=1) / dt
    assert v.max() < 0.26                                                # 最快 = 提筆移動速度
    pen = np.array([q[1] for q in poses])
    assert np.allclose(p[pen, 0], 0.52)                                  # 下筆一定在寫字的平面上
    assert v[pen[1:]].max() < 0.16                                       # 下筆最快 = speed
    assert {q[3] for q in poses if q[1]} == set(range(plan.n_strokes))   # 每一筆都有寫到
    letters = [q[2] for q in poses if q[1]]
    assert letters == sorted(letters) and letters[0] == 0 and letters[-1] == 7     # 照順序寫
    assert not pen[ts > plan.pen_end].any() and pen[ts < plan.pen_end].any()       # pen_end = 最後一筆寫完
    assert plan.pen_end < plan.total


def test_writing_splits_sharp_corners_but_not_curves():
    m = aw.layout("M", 0, 0, 0, 1.0)[0][1]
    assert len(aw._split_corners(m)) == 3                                # M 底部兩個折回的尖角
    big_l = aw.layout("L", 0, 0, 0, 1.0)[0][1]
    assert len(aw._split_corners(big_l)) == 1                            # L 兩個圈都是平滑的，一筆到底


def test_title_font_clawsmas_centered_upright_and_separate_letters():
    strokes = aw.layout("CLAWSMAS", 0.52, 0.0, 0.37, 0.095, font="title")
    assert sorted({i for i, _ in strokes}) == list(range(8))
    assert [i for i, _ in strokes].count(2) == 2 and [i for i, _ in strokes].count(6) == 2      # A 有一橫
    pts = np.vstack([p for _, p in strokes])
    assert np.allclose(pts[:, 0], 0.52)
    assert 0.5 * (pts[:, 1].min() + pts[:, 1].max()) == pytest.approx(0.0)
    assert pts[:, 2].min() == pytest.approx(0.37, abs=0.002) and pts[:, 2].max() == pytest.approx(0.37 + 0.095, abs=0.002)
    assert np.ptp(pts[:, 1]) < 0.60                                     # 跟 Miis Lab 差不多寬，鏡頭看得到
    for _, p in strokes:
        assert np.linalg.norm(np.diff(p, axis=0), axis=1).max() < 0.05 * 0.095
    boxes = {}
    for i, p in strokes:                                                # 字和字分開：左右不重疊
        lo, hi = boxes.get(i, (np.inf, -np.inf))
        boxes[i] = (min(lo, p[:, 1].min()), max(hi, p[:, 1].max()))
    for i in range(7):
        assert boxes[i][1] < boxes[i + 1][0]


def test_title_font_corners():
    def pieces(ch):
        return [len(aw._split_corners(p)) for _, p in aw.layout(ch, 0, 0, 0, 1.0, font="title")]
    assert pieces("C") == [1] and pieces("S") == [1]                    # 圓的字一筆滑過去
    assert pieces("L") == [2] and pieces("A") == [2, 1]
    assert pieces("W") == [4] and pieces("M") == [4]


def test_writing_plan_clawsmas():
    start, rest = np.array([0.6, 0.36, 0.16]), np.array([0.3, 0.42, 0.47])
    plan = aw.WritingPlan("CLAWSMAS", start, 0.52, 0.0, 0.37, 0.095, speed=0.15, rest=rest, font="title")
    ts = np.arange(0.0, plan.total + 0.5, 1 / 120)
    poses = [plan.pose(t) for t in ts]
    letters = [q[2] for q in poses if q[1]]
    assert letters == sorted(letters) and set(letters) == set(range(8))
    assert {q[3] for q in poses if q[1]} == set(range(plan.n_strokes)) and plan.n_strokes == 10
    assert plan.total < 45.0


def test_dance_style_param_lives_on_the_dance_page():
    t = tuning.Tuning(path=None)
    cfg = type("Cfg", (), {"arm_mode": "rate", **{p.key: 1.0 for p in tuning.PARAMS if p.where == "local"}})()
    cfg.arm_mode = "rate"
    telem = {"params": {"dance_style": 2.0}, "param_defaults": {"dance_style": 2.0}}
    params = [r[0] for r in t.rows(cfg, telem)]
    dance = t.rows(cfg, telem, page="dance")
    assert "dance_style" not in params and [r[0] for r in dance] == ["dance_style", "write_text"]
    assert dance[0][2] == "輪流（先寫字、再跳舞）"
    assert t.adjust("dance_style", 1, cfg, telem=telem) == 0.0                     # 選項循環：輪流 -> 跳舞
    assert t.isaac_params()["dance_style"] == 0.0


def test_dance_view_for_writing():
    v = tuning.dance_view({"dance": {"t": 4.0, "test": True, "style": "write", "text": "Miis Lab", "letter": 2,
                                     "done": False, "progress": 0.3}})
    assert v["style"] == "write" and v["letter"] == 2 and v["text"] == "Miis Lab" and v["move"] is None


def test_still_time_counts_an_object_that_stays_put_even_if_physics_reports_speed():
    still = {}
    p = np.array([0.423, -0.406, 0.158])
    t = 0.0
    for _ in range(20):                                    # 位置只抖 1 mm：照樣累加
        t = rules.still_time(still, 0, p + np.array([0.001, 0.0, 0.0]) * (_ % 2), 1 / 60)
    assert t >= 0.3
    assert rules.still_time(still, 0, p + np.array([0.0, 0.01, 0.0]), 1 / 60) == 0.0   # 真的動了：重新計時
    assert rules.still_time(still, 1, p, 1 / 60) == 0.0    # 每個物體分開算


def test_new_game_starts_with_no_still_timers():
    assert rules.new_game()["still"] == {}


def test_tutorial_front_back_follows_view_and_ignores_wrong_way():
    t = tut.Tutorial()
    t.start(_telem(yaw=90.0))                    # 視角轉過：「前」= 世界 +y
    t.update(True, _telem(yaw=90.0), 0.0)
    assert t.step == tut.FWD_STEP and "往前推" in t.view()["title"]
    t.update(True, _telem(tcp=(0.30, 0.0, 0.3), yaw=90.0), 0.1)                     # 往 -x 走 20 cm：不是「前」
    assert t.step == tut.FWD_STEP
    t.update(True, _telem(tcp=(0.30, -0.05, 0.3), yaw=90.0), 0.2)                   # 先往後一點
    t.update(True, _telem(tcp=(0.30, 0.02, 0.3), yaw=90.0), 0.3)                    # 從最後面算才 7 cm
    assert t.step == tut.FWD_STEP
    t.update(True, _telem(tcp=(0.30, 0.04, 0.3), yaw=90.0), 0.4)                    # 9 cm
    assert t.step == tut.BACK_STEP and "往後拉" in t.view()["title"]
    t.update(True, _telem(tcp=(0.30, -0.05, 0.3), yaw=90.0), 0.5)
    assert t.step == tut.GRAB_STEP


def test_tutorial_front_back_waits_for_telemetry():
    t = tut.Tutorial()
    t.start(None)
    t.update(True, None, 0.0)
    t.update(True, None, 0.1)
    assert t.step == tut.FWD_STEP                 # 沒有 Isaac 遙測：停在這一步
