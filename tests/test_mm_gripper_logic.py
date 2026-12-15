# 離線測試 python/mm_gripper 的手部幾何 / 手勢邏輯 / 協定（只需要 numpy + pytest，不需要相機 / 模型 / Isaac Sim）
#   python -m pytest tests/test_mm_gripper_logic.py -q
#
# mm_class 也有同名的 gesture_logic / mm_protocol，同一次 pytest 會共用 sys.modules，
# 所以這裡用檔案路徑載入成不同的模組名稱，兩邊的測試可以一起跑。
import importlib.util
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MY_DIR = os.path.join(ROOT, "python", "mm_gripper")
if MY_DIR not in sys.path:
    sys.path.append(MY_DIR)                        # gesture_logic 內部 import hand_geometry（只有 mm_gripper 有）


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(MY_DIR, filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


hg = _load("hand_geometry", "hand_geometry.py")
gl = _load("mm_gripper_gesture_logic", "gesture_logic.py")
proto = _load("mm_gripper_protocol", "mm_protocol.py")
tuning = _load("mm_gripper_tuning", "tuning.py")

W, H = 1280, 720
DT = 1 / 30
RIGHT_C = (900, 380)
LEFT_C = (300, 400)
FIST = {"A": (85, 170), "B": (85, 170)}


def right(center=RIGHT_C, scale=110.0, **kw):
    kw.setdefault("label", "Right")
    return hg.synthetic_hand(center, scale, **kw)


def left_fist(center=LEFT_C):
    return hg.synthetic_hand(center, 90.0, curl=FIST, others_curl=(85, 170), label="Left")


def left_open(center=LEFT_C):
    return hg.synthetic_hand(center, 90.0, label="Left")


def left_point(center=LEFT_C):
    return hg.synthetic_hand(center, 90.0, curl={"A": (0, 0), "B": (85, 170)}, others_curl=(85, 170), label="Left")


class Clock:
    def __init__(self):
        self.t = 0.0

    def run(self, mapper, hands_fn, n):
        out = None
        for _ in range(n):
            self.t += DT
            out = mapper.update(hands_fn() if callable(hands_fn) else hands_fn, W, H, self.t)
        return out


# ------------------------------------------------------------
# 手部幾何
# ------------------------------------------------------------
def test_depth_from_palm_size():
    f = hg.focal_px(W, 70.0)
    p1 = hg.hand_position_cam((W / 2, H / 2), 100.0, W, H, 70.0, 0.09)
    p2 = hg.hand_position_cam((W / 2, H / 2), 200.0, W, H, 70.0, 0.09)
    assert p1[2] == pytest.approx(f * 0.09 / 100.0)
    assert p2[2] == pytest.approx(p1[2] / 2)        # 手掌變兩倍大 = 距離一半
    p3 = hg.hand_position_cam((W / 2 + 100, H / 2 - 50), 100.0, W, H, 70.0, 0.09)
    assert p3[0] == pytest.approx(100 * p1[2] / f)  # 右邊 = +X
    assert p3[1] < 0                                # 往上 = -Y


@pytest.mark.parametrize("axis", [0, 1])
def test_palm_size_survives_foreshortening(axis):
    """手掌側過去（寬被壓縮）或倒下（長被壓縮）時，手掌大小幾乎不變 -> 深度不會亂跳"""
    h = right(has_z=False)
    L, B = hg.palm_axes(h.landmarks, use_z=False)
    ratio = B / L
    base = hg.palm_size_px(h.landmarks, use_z=False, breadth_ratio=ratio)
    lm = h.landmarks.copy()
    c = lm[:, :2].mean(axis=0)
    lm[:, axis] = c[axis] + (lm[:, axis] - c[axis]) * np.cos(np.radians(50))
    size = hg.palm_size_px(lm, use_z=False, breadth_ratio=ratio)
    assert size == pytest.approx(base, rel=0.12)


def test_finger_features_3d_open_vs_fist():
    rng = hg.DEFAULT_RANGES["3d"]
    open_f = hg.finger_features(right())
    fist_f = hg.finger_features(right(curl=FIST, thumb=(1.0, 1.0)))
    for j in ("A", "B"):
        assert hg.normalize(open_f[j][0], rng[j][0]) < 0.1
        assert hg.normalize(open_f[j][1], rng[j][1]) < 0.1
        assert hg.normalize(fist_f[j][0], rng[j][0]) > 0.9
        assert hg.normalize(fist_f[j][1], rng[j][1]) > 0.9
    assert hg.normalize(fist_f["C"][0], rng["C"][0]) > 0.8      # 大拇指對掌
    assert hg.normalize(fist_f["C"][1], rng["C"][1]) > 0.5      # 大拇指彎曲


def test_root_and_distal_are_independent():
    """只彎根部 / 只彎中段末段 -> 分別對應 _2 / _3"""
    rng = hg.DEFAULT_RANGES["3d"]["A"]
    root_only = hg.finger_features(right(curl={"A": (80, 0)}))["A"]
    tip_only = hg.finger_features(right(curl={"A": (0, 150)}))["A"]
    assert hg.normalize(root_only[0], rng[0]) > 0.9 and hg.normalize(root_only[1], rng[1]) < 0.1
    assert hg.normalize(tip_only[0], rng[0]) < 0.1 and hg.normalize(tip_only[1], rng[1]) > 0.8


def test_finger_features_2d_monotonic():
    """YOLO（沒有 z）：彎起來長度比變小，正規化後要比張開大"""
    rng = hg.DEFAULT_RANGES["2d"]
    o = hg.finger_features(right(has_z=False))
    f = hg.finger_features(right(curl=FIST, thumb=(1.0, 0.5), has_z=False))
    for j in ("A", "B", "C"):
        assert hg.normalize(f[j][0], rng[j][0]) > hg.normalize(o[j][0], rng[j][0]) + 0.5


# ------------------------------------------------------------
# 手形 / 左右手分配
# ------------------------------------------------------------
def test_left_hand_poses():
    assert gl.classify_pose(left_fist().landmarks) == gl.POSE_FIST
    assert gl.classify_pose(left_open().landmarks) == gl.POSE_OPEN
    assert gl.classify_pose(left_point().landmarks) == gl.POSE_POINT


def test_track_assignment_keeps_right_hand_across_midline():
    prev = {"right": np.array([660.0, 380.0]), "left": None}
    h = right(center=(600, 380))                   # 右手稍微跨過中線到左半邊
    out = gl.assign_hands([h], W, "track", prev)
    assert out["right"] is h and out["left"] is None
    out = gl.assign_hands([h], W, "side", prev)    # side 模式就會判成左手
    assert out["left"] is h


def test_two_hands_without_history_use_screen_side():
    out = gl.assign_hands([left_open(), right()], W, "track", {})
    assert out["right"].label == "Right" and out["left"].label == "Left"


# ------------------------------------------------------------
# 離合 + 位置對應
# ------------------------------------------------------------
def test_no_clutch_without_left_fist():
    m, c = gl.GestureMapper(), Clock()
    out = c.run(m, [right(), left_open()], 20)
    assert not out.clutch and np.allclose(out.hand, 0)


def test_clutch_and_position_mapping():
    cfg = gl.MapperConfig(arm_mode="position")
    m, c = gl.GestureMapper(cfg), Clock()
    out = c.run(m, [right(), left_fist()], 60)
    assert out.clutch and out.clutch_id == 1
    assert np.allclose(out.hand, 0, atol=1e-3)     # 握住那一刻 = 起點
    z = m.right.pos_cam[2]
    f = hg.focal_px(W, cfg.hfov_deg)
    band = cfg.deadband_xy_m
    # 右手往右 100 px、往上 50 px（防抖死區會吃掉一點點）
    out = c.run(m, [right(center=(RIGHT_C[0] + 100, RIGHT_C[1] - 50)), left_fist()], 60)
    assert out.hand[0] == pytest.approx(cfg.gain_xy * (100 * z / f - band), rel=0.05)
    assert out.hand[1] == pytest.approx(cfg.gain_xy * (50 * z / f - band), rel=0.05)
    assert abs(out.hand[2]) < 0.01
    # 手靠近鏡頭（手掌變大）= 前
    out = c.run(m, [right(center=(RIGHT_C[0] + 100, RIGHT_C[1] - 50), scale=130.0), left_fist()], 120)
    expected = cfg.gain_depth * (z - f * cfg.palm_m / 130.0 - cfg.deadband_depth_m)
    assert out.hand[2] == pytest.approx(expected, rel=0.1)
    assert out.hand[2] > 0


def test_depth_invert():
    m, c = gl.GestureMapper(gl.MapperConfig(depth_invert=True)), Clock()
    c.run(m, [right(), left_fist()], 60)
    out = c.run(m, [right(scale=130.0), left_fist()], 120)
    assert out.hand[2] < 0


def test_reclutch_resets_origin():
    m, c = gl.GestureMapper(), Clock()
    c.run(m, [right(), left_fist()], 40)
    out = c.run(m, [right(center=(1000, 380)), left_fist()], 40)
    assert out.hand[0] > 0.05
    out = c.run(m, [right(center=(1000, 380)), left_open()], 10)      # 放開離合
    assert not out.clutch and np.allclose(out.hand, 0)
    out = c.run(m, [right(center=(800, 380)), left_open()], 30)       # 手移回去（手臂不動）
    out = c.run(m, [right(center=(800, 380)), left_fist()], 10)       # 再握住
    assert out.clutch and out.clutch_id == 2
    assert np.allclose(out.hand, 0, atol=1e-3)


def test_waiting_for_right_hand():
    m, c = gl.GestureMapper(), Clock()
    out = c.run(m, [left_fist()], 20)
    assert out.waiting_right and not out.clutch


def test_jump_reanchors():
    m, c = gl.GestureMapper(gl.MapperConfig(pos_min_cutoff=50.0, size_min_cutoff=50.0)), Clock()
    c.run(m, [right(), left_fist()], 30)
    out = c.run(m, [right(scale=40.0), left_fist()], 1)               # 手掌突然縮小很多（誤偵測）
    assert out.clutch_id == 2
    assert np.allclose(out.hand, 0, atol=1e-6)


def test_default_gain_is_reduced_and_isotropic():
    cfg = gl.MapperConfig()
    assert cfg.gain_xy == cfg.gain_depth == 0.7     # 手移 10 cm -> 手臂移 7 cm（原本 1:1 太敏感）


def test_deadband_suppresses_jitter():
    """手掌中心 ±2 px 抖動（約 ±1.6 mm）-> 輸出不動"""
    m, c = gl.GestureMapper(gl.MapperConfig(pos_min_cutoff=50.0, size_min_cutoff=50.0)), Clock()
    c.run(m, [right(), left_fist()], 30)
    outs = [c.run(m, [right(center=(RIGHT_C[0] + (2 if k % 2 else -2), RIGHT_C[1])), left_fist()], 1).hand.copy()
            for k in range(40)]
    assert max(abs(o[0]) for o in outs) < 1e-6


def test_scale_gain_reanchors_and_clamps():
    m, c = gl.GestureMapper(), Clock()
    c.run(m, [right(), left_fist()], 30)
    c.run(m, [right(center=(1000, 380)), left_fist()], 40)
    cid = m.clutch_id
    g0 = m.cfg.gain_xy
    gx, _ = m.scale_gain(0.8)
    assert gx == pytest.approx(0.8 * g0) and m.clutch_id == cid + 1     # 改倍率 = 新起點，手臂不會跳
    out = c.run(m, [right(center=(1000, 380)), left_fist()], 1)
    assert np.allclose(out.hand, 0, atol=1e-6)
    for _ in range(30):
        m.scale_gain(0.5)
    assert m.cfg.gain_xy == pytest.approx(m.cfg.gain_range[0])


# ------------------------------------------------------------
# 夾爪
# ------------------------------------------------------------
def test_grip_follows_fingers_even_without_clutch():
    m, c = gl.GestureMapper(), Clock()
    out = c.run(m, [right()], 30)
    assert all(out.grip[j].max() < 0.1 for j in "ABC")
    out = c.run(m, [right(curl=FIST, thumb=(1.0, 1.0))], 30)
    assert not out.clutch
    assert out.grip["A"][0] > 0.9 and out.grip["B"][0] > 0.9 and out.grip["C"][0] > 0.8


def test_grip_curve_softens_small_bends_but_fist_still_full():
    half = {"A": (30, 55), "B": (30, 55)}
    vals = {}
    for expo in (1.0, 1.6):
        m, c = gl.GestureMapper(gl.MapperConfig(grip_expo=expo)), Clock()
        vals[expo] = c.run(m, [right(curl=half)], 30).grip["A"][0]
        out = c.run(m, [right(curl=FIST, thumb=(1.0, 1.0))], 30)
        assert out.grip["A"][0] > 0.9                                       # 握到底照樣是滿的
    assert 0.1 < vals[1.0] < 0.7 and vals[1.6] == pytest.approx(vals[1.0] ** 1.6, abs=0.03)


def test_thumb_jitter_is_suppressed_but_full_close_still_reaches_one():
    """大拇指的彎曲度估得比較抖：小幅來回跳時 C 爪不跟著抖，握到底照樣 = 1、張開照樣 = 0"""
    m, c = gl.GestureMapper(), Clock()
    c.run(m, [right(curl=FIST, thumb=(0.6, 0.6))], 60)
    vals = [c.run(m, [right(curl=FIST, thumb=(0.6 + (0.04 if k % 2 else -0.04),) * 2)], 1).grip["C"].copy()
            for k in range(60)]
    assert np.ptp(np.array(vals), axis=0).max() < 0.01
    assert c.run(m, [right(curl=FIST, thumb=(1.0, 1.0))], 60).grip["C"][0] == 1.0
    assert c.run(m, [right()], 60).grip["C"].max() == 0.0


def test_grasp_level_ignores_grip_curve():
    """夾爪曲線只改變手指看起來怎麼動：手彎到一樣的程度，送給 Isaac 判斷「夾住」的 grasp 都一樣
    （夾住 / 放開的門檻 0.2~0.35 附近；彎很少時防抖死區讓反推回來的值偏差大一點，不影響判斷）"""
    half = {"A": (45, 75), "B": (45, 75)}
    vals = {}
    for expo in (1.0, 2.0):
        m, c = gl.GestureMapper(gl.MapperConfig(grip_expo=expo)), Clock()
        out = c.run(m, [right(curl=half)], 30)
        vals[expo] = (out.grip["A"][0], out.grasp)
    assert vals[2.0][0] < vals[1.0][0] - 0.1                          # 曲線 2.0：夾爪指令小很多
    assert vals[2.0][1] == pytest.approx(vals[1.0][1], abs=0.03)       # grasp 一樣
    m, c = gl.GestureMapper(gl.MapperConfig(grip_expo=2.0)), Clock()
    assert c.run(m, [right(curl=FIST, thumb=(1.0, 1.0))], 30).grasp > 0.9
    assert c.run(m, [right()], 30).grasp < 0.05


def test_index_maps_to_A_middle_to_B():
    m, c = gl.GestureMapper(), Clock()
    out = c.run(m, [right(curl={"A": (80, 150), "B": (0, 0)}, others_curl=(0, 0))], 30)
    assert out.grip["A"][0] > 0.9 and out.grip["B"][0] < 0.1


def test_grip_holds_when_hand_lost():
    m, c = gl.GestureMapper(), Clock()
    c.run(m, [right(curl=FIST, thumb=(1.0, 1.0))], 30)
    out = c.run(m, [], 30)                          # 右手不見了 1 秒
    assert out.grip["A"][0] > 0.9                   # 維持最後姿態
    m.open_gripper()
    out = c.run(m, [], 1)
    assert out.grip["A"][0] == 0.0


def test_grip_lock():
    m, c = gl.GestureMapper(), Clock()
    c.run(m, [right(curl=FIST, thumb=(1.0, 1.0))], 30)
    assert m.toggle_grip_lock()
    out = c.run(m, [right()], 30)                   # 手張開，但鎖住了
    assert out.grip["A"][0] > 0.9


def test_finger_spread_does_not_change_grip():
    """A/B 爪固定三指對稱：食指中指張開 / 併攏不影響輸出"""
    m, c = gl.GestureMapper(), Clock()
    a = c.run(m, [right(spread_deg=2.0)], 40)
    b = c.run(m, [right(spread_deg=30.0)], 40)
    assert not hasattr(a, "spread")
    for j in "ABC":
        assert np.allclose(a.grip[j], b.grip[j], atol=0.05)


def test_low_confidence_finger_keeps_previous_value():
    m, c = gl.GestureMapper(), Clock()
    c.run(m, [right(curl=FIST, has_z=False)], 30)
    a_before = m.right.grip["A"].copy()
    h = right(has_z=False)
    h.kp_conf = np.ones(21)
    h.kp_conf[list(hg.INDEX)] = 0.1                 # 食指被擋住
    c.run(m, [h], 30)
    assert np.allclose(m.right.grip["A"], a_before)
    assert m.right.grip["B"][0] < a_before[0]       # 中指照常更新


# ------------------------------------------------------------
# 視角 / 回原位
# ------------------------------------------------------------
def test_left_point_controls_camera():
    m, c = gl.GestureMapper(), Clock()
    c.run(m, [right(), left_point()], 10)
    out = c.run(m, [right(), left_point(center=(LEFT_C[0] + 150, LEFT_C[1]))], 40)
    assert out.cam_orbit > 0.5 and abs(out.cam_zoom) < 0.1 and not out.clutch
    out = c.run(m, [right(), left_point(center=(LEFT_C[0], LEFT_C[1] - 150))], 40)
    assert out.cam_zoom > 0.5


def test_home_key_needs_home_zone():
    m, c = gl.GestureMapper(gl.MapperConfig(clutch_mode="one_hand")), Clock()
    home, _ = m.home_px("right", W, H)
    out = c.run(m, [right(center=tuple(home))], 30)
    cid = out.clutch_id
    m.home()
    out = c.run(m, [right(center=tuple(home))], 30)                        # 手本來就在圓圈裡：停一下就重新起算
    assert out.clutch and out.clutch_id == cid + 1



def test_recenter_hands_needs_both_hands_back_in_their_circles():
    m, c = gl.GestureMapper(gl.MapperConfig(clutch_mode="one_hand")), Clock()
    home_r, _ = m.home_px("right", W, H)
    home_l, _ = m.home_px("left", W, H)
    away_r = (home_r[0] + 90, home_r[1] + 120)                              # 圓圈外，但還在自己那半邊
    away_l = (home_l[0] - 90, home_l[1] + 120)
    out = c.run(m, [right(center=tuple(home_r)), left_point(center=tuple(home_l))], 30)
    assert m.right.ready and m.left.ready and out.clutch
    cid = out.clutch_id
    m.recenter_hands()
    assert not m.right.ready and not m.left.ready and m.left.mode == gl.LEFT_IDLE
    out = c.run(m, [right(center=away_r), left_point(center=away_l)], 30)   # 手不在圓圈裡：都不生效
    assert not out.clutch and not m.right.ready and not m.left.ready and m.left.mode == gl.LEFT_IDLE
    out = c.run(m, [right(center=tuple(home_r)), left_point(center=tuple(home_l))], 30)
    assert out.clutch and out.clutch_id == cid + 1 and m.right.ready and m.left.ready
    assert m.left.mode == gl.LEFT_CAMERA


# ------------------------------------------------------------
# 校正
# ------------------------------------------------------------
def test_calibration_session_updates_ranges():
    cal = gl.Calibration()
    sess = gl.CalibrationSession(cal, "3d", prep_sec=0.2, capture_sec=0.5)
    assert [name for name, _ in sess.STEPS] == ["open", "fist"]   # 只有張開 -> 握拳兩步
    poses = {0: right(), 1: right(curl=FIST, thumb=(1.0, 1.0))}
    t = 0.0
    while not sess.done and t < 10:
        t += DT
        sess.update(poses[min(sess.step, 1)], t)
    assert sess.done and cal.source == "calibrated", sess.message
    m, c = gl.GestureMapper(calibration=cal), Clock()
    out = c.run(m, [right(curl=FIST, thumb=(1.0, 1.0))], 40)
    assert out.grip["C"][0] > 0.9 and out.grip["C"][1] > 0.9      # 大拇指用自己的範圍後可以彎到底
    out = c.run(m, [right()], 40)
    assert all(out.grip[j].max() < 0.05 for j in "ABC")


def test_calibration_waits_for_hand_before_timing():
    cal = gl.Calibration()
    sess = gl.CalibrationSession(cal, "3d", prep_sec=0.2, capture_sec=0.5)
    t = 0.0
    while t < 5.0:                                                 # 剛啟動、玩家還沒就位：不計時、不判失敗
        t += DT
        sess.update(None, t)
    assert sess.waiting and sess.retries == 0 and not sess.warning and sess.progress(t) == (0, "prep", 0.0)
    poses = {0: right(), 1: right(curl=FIST, thumb=(1.0, 1.0))}
    while not sess.done and t < 15:
        t += DT
        sess.update(poses[min(sess.step, 1)], t)
    assert sess.done and cal.source == "calibrated" and sess.retries == 0, sess.message


def test_calibration_waits_for_hand_in_circle_and_restarts_step_when_it_leaves():
    cal = gl.Calibration()
    sess = gl.CalibrationSession(cal, "3d", prep_sec=0.2, capture_sec=0.5)
    t = 0.0
    while t < 2.0:                                                 # 右手在畫面裡但不在圓圈：不計時
        t += DT
        sess.update(right(), t, in_zone=False)
    assert sess.waiting and sess.view(t)["step_progress"] == 0.0 and sess.pose_ok
    while t < 2.4:                                                 # 進圓圈：開始跑
        t += DT
        sess.update(right(), t, in_zone=True)
    assert not sess.waiting and 0 < sess.view(t)["step_progress"] < 1
    sess.update(right(), t + 0.1, in_zone=False)                   # 晃出去一下：還不算離開
    assert not sess.waiting and not sess.warning
    t += 0.1
    while t < 3.2:                                                 # 離開太久：這一步重來、說明原因、不扣重試次數
        t += DT
        sess.update(None, t, in_zone=False)
    assert sess.waiting and sess.step == 0 and sess.retries == 0 and "圓圈" in sess.warning
    assert sess.pose_ok is None
    poses = {0: right(), 1: right(curl=FIST, thumb=(1.0, 1.0))}
    sess.update(poses[0], t + DT, in_zone=True)
    assert not sess.warning                                        # 回到圓圈：提示收掉
    while not sess.done and t < 15:
        t += DT
        sess.update(poses[min(sess.step, 1)], t, in_zone=True)
    assert sess.done and cal.source == "calibrated", sess.message


def test_calibration_view_reports_pose_feedback():
    sess = gl.CalibrationSession(gl.Calibration(), "3d", prep_sec=0.2, capture_sec=0.5)
    sess.update(right(curl=FIST), 0.1)                             # 第 1 步要張開，握著拳 = 手勢不對
    view = sess.view(0.1)
    assert view["pose"] == "open" and view["pose_text"] == "手張開" and view["pose_ok"] is False
    assert view["remaining"] == pytest.approx(0.7)


def test_calibration_save_load(tmp_path):
    cal = gl.Calibration()
    cal.ranges["3d"]["A"] = ((11.0, 77.0), (22.0, 155.0))
    cal.breadth_ratio["2d"] = 0.66
    path = str(tmp_path / "c.json")
    cal.save(path)
    back = gl.Calibration.load(path)
    assert tuple(map(tuple, back.ranges["3d"]["A"])) == ((11.0, 77.0), (22.0, 155.0))
    assert back.breadth_ratio["2d"] == pytest.approx(0.66)


# ------------------------------------------------------------
# 協定
# ------------------------------------------------------------
def test_protocol_roundtrip():
    grip = {j: np.array([0.5, 0.25]) for j in "ABC"}
    msg = proto.make_cmd(3, 99, True, 2, np.array([0.1, -0.2, 0.3]), grip, 0.5, -0.5, False, "home", 4)
    back = proto.decode(proto.encode(msg))
    assert back["clutch"] and back["clutch_id"] == 2 and back["hand"] == [0.1, -0.2, 0.3]
    assert back["grip"]["A"] == [0.5, 0.25] and back["cam_orbit"] == 0.5 and back["event"] == "home"
    assert "spread" not in back
    none = proto.decode(proto.encode(proto.make_cmd(1, 1, False, 0, [0, 0, 0], None, grasp=0.5)))
    assert none["grip"] is None and "grasp" not in none            # 沒有夾爪資料就不送 grasp
    assert proto.decode(proto.encode(proto.make_cmd(1, 1, False, 0, [0, 0, 0], grip, grasp=0.6)))["grasp"] == 0.6
    assert proto.decode(b"\xff\x00") is None
    vel = proto.decode(proto.encode(proto.make_cmd(1, 1, True, 0, [0, 0, 0], None, vel=[0.1, 0, -0.05])))
    assert vel["vel"] == [0.1, 0.0, -0.05]                          # 搖桿模式：Isaac 端照速度連續移動
    assert "vel" not in proto.make_cmd(1, 1, False, 0, [0, 0, 0], None, vel=[0.1, 0, 0])   # 沒握住不送
    assert "vel" not in proto.make_cmd(1, 1, True, 0, [0, 0, 0], None)                      # 位置模式 / 舊版
    view = {"index": 3, "total": 8, "title": "手往下，讓夾爪套住物體", "hint": "桌上的圓圈變綠色", "done": False}
    tut = proto.decode(proto.encode(proto.make_cmd(1, 1, False, 0, [0, 0, 0], None, tutorial=view)))
    assert tut["tutorial"] == view                                  # Isaac 螢幕 1 也顯示教學這一步
    assert "tutorial" not in proto.make_cmd(1, 1, False, 0, [0, 0, 0], None, tutorial=None)
    assert proto.make_cmd(1, 1, False, 0, [0, 0, 0], None, stage="ready")["stage"] == "ready"   # 螢幕 1 的「準備好了！」



# ------------------------------------------------------------
# YOLO26 + MediaPipe 結合
# ------------------------------------------------------------
def _as_yolo(hand, shift=(0.0, 0.0), conf=1.0):
    lm = hand.landmarks.copy()
    lm[:, :2] += shift
    lm[:, 2] = 0.0
    return hg.Hand(landmarks=lm, has_z=False, score=0.9, kp_conf=np.full(21, conf))


def test_fusion_averages_position_but_fingers_use_mediapipe():
    m = right(curl={"A": (60, 80)})
    y = _as_yolo(m, shift=(10.0, -6.0))
    out = hg.fuse_hands([m], [y], 0.0, hg.ZMemory())
    assert len(out) == 1 and out[0].source == "both" and out[0].has_z
    assert np.allclose(out[0].landmarks[:, :2], m.landmarks[:, :2] + [5.0, -3.0])     # 左右上下取平均
    assert np.allclose(out[0].landmarks[:, 2], m.landmarks[:, 2])                     # z 用 MediaPipe
    assert np.allclose(out[0].finger_lm, m.landmarks)                                  # 手指用 MediaPipe 原始點
    assert hg.finger_features(out[0]) == hg.finger_features(m)


def test_fusion_ignores_low_confidence_yolo_points():
    m = right()
    y = _as_yolo(m, shift=(20.0, 0.0))
    y.kp_conf[list(hg.INDEX)] = 0.1
    out = hg.fuse_hands([m], [y], 0.0, hg.ZMemory())[0]
    assert np.allclose(out.landmarks[list(hg.INDEX), 0], m.landmarks[list(hg.INDEX), 0])
    assert np.allclose(out.landmarks[list(hg.MIDDLE), 0], m.landmarks[list(hg.MIDDLE), 0] + 10.0)


def test_fusion_yolo_only_holds_grip_and_borrows_z():
    zm = hg.ZMemory(max_age=0.5)
    m = right()
    hg.fuse_hands([m], [_as_yolo(m)], 0.0, zm)                    # 先記住 MediaPipe 的 z
    out = hg.fuse_hands([], [_as_yolo(m, shift=(4.0, 0.0))], 0.2, zm)
    assert out[0].source == "yolo" and out[0].hold_grip and out[0].has_z
    z_rel = out[0].landmarks[:, 2] - out[0].landmarks[0, 2]
    assert np.allclose(z_rel, m.landmarks[:, 2] - m.landmarks[0, 2], atol=1e-6)
    late = hg.fuse_hands([], [_as_yolo(m)], 2.0, zm)              # 太久沒有 MediaPipe：沒得借
    assert late[0].hold_grip and not late[0].has_z


def test_fusion_keeps_unmatched_hands_separate():
    m = right()
    far = _as_yolo(left_open())
    out = hg.fuse_hands([m], [far], 0.0, hg.ZMemory())
    assert sorted(h.source for h in out) == ["mediapipe", "yolo"]


def test_hold_grip_frames_do_not_change_gripper():
    m, c = gl.GestureMapper(), Clock()
    c.run(m, [right(curl=FIST, thumb=(1.0, 1.0))], 30)
    before = {j: m.right.grip[j].copy() for j in "ABC"}
    h = _as_yolo(right())                                         # 只有 YOLO、手張開
    h.hold_grip = True
    out = c.run(m, [h], 20)
    assert m.right.present and all(np.allclose(out.grip[j], before[j]) for j in "ABC")


# ------------------------------------------------------------
# 校正：手勢不對要重來；全部分不出來不存檔
# ------------------------------------------------------------
def _run_calib(sess, pose_fn, limit=30.0):
    t = 0.0
    while not sess.done and t < limit:
        t += DT
        sess.update(pose_fn(sess), t)
    return t


def test_calibration_retries_wrong_pose():
    cal = gl.Calibration()
    sess = gl.CalibrationSession(cal, "3d", prep_sec=0.1, capture_sec=0.4)
    seen_warning = []

    def pose(s):
        if s.warning:
            seen_warning.append(s.warning)
        if s.step == 0 and not seen_warning:
            return right(curl=FIST)                                  # 第 1 步故意握拳
        return right() if s.step == 0 else right(curl=FIST, thumb=(1.0, 1.0))

    _run_calib(sess, pose)
    assert seen_warning and "張開" in seen_warning[0]
    assert sess.done and cal.source == "calibrated"
    assert any(line.strip().startswith("✓") for line in sess.report)


def test_calibration_without_difference_is_not_saved():
    cal = gl.Calibration()
    before = json_dump(cal)
    sess = gl.CalibrationSession(cal, "3d", prep_sec=0.1, capture_sec=0.4)
    sess.EXPECT = {"open": gl.POSE_OPEN, "fist": gl.POSE_OPEN}       # 讓手勢檢查通過，但兩步都張開
    _run_calib(sess, lambda s: right())
    assert sess.done and "失敗" in sess.message and cal.source == "default"
    assert json_dump(cal) == before
    assert all(line.strip().startswith("✗") for line in sess.report) and len(sess.report) == 6


def short_fingers(hand, k=0.7):
    """四指（不含拇指）縮短成 k 倍：模擬手指比較短的手（小朋友）"""
    lm = hand.landmarks.copy()
    for chain in (hg.INDEX, hg.MIDDLE, hg.RING, hg.PINKY):
        base = lm[chain[0]].copy()
        for i in chain[1:]:
            lm[i] = base + (lm[i] - base) * k
    return hg.Hand(landmarks=lm, has_z=True, label=hand.label)


def test_extended_fingers_per_finger_threshold():
    lm = right().landmarks
    ext = gl.finger_extension(lm)
    assert np.all(ext > 1.2)                                         # 張開：指尖比第二指節離手腕遠很多
    assert gl.extended_fingers(lm) == (True,) * 4
    thr = [1.15, ext[1] + 0.01, 1.15, 1.15]                          # 只把中指的門檻調到比自己的比例高
    assert gl.extended_fingers(lm, thr) == (True, False, True, True)


def test_calibration_learns_extend_ratio_for_short_fingers():
    """手指短的人：手放鬆微彎時原本的門檻判斷不成張開，校正後用自己的門檻就可以"""
    relaxed = short_fingers(right(curl={"A": (35, 35), "B": (35, 35)}, others_curl=(35, 35)))
    assert gl.classify_pose(relaxed.landmarks) != gl.POSE_OPEN
    cal = gl.Calibration()
    sess = gl.CalibrationSession(cal, "3d", prep_sec=0.1, capture_sec=0.4)
    _run_calib(sess, lambda s: short_fingers(right() if s.step == 0 else right(curl=FIST, thumb=(1.0, 1.0))))
    assert sess.done and cal.source == "calibrated", sess.message
    assert all(gl.EXTEND_RANGE[0] <= v < gl.EXTEND_RATIO for v in cal.extend_ratio)
    assert sum("伸直比例" in line and "✓" in line for line in sess.report) == 4
    assert gl.classify_pose(relaxed.landmarks, cal.extend_ratio) == gl.POSE_OPEN
    point = short_fingers(right(curl={"A": (0, 0), "B": (85, 170)}, others_curl=(85, 170)))
    fist = short_fingers(right(curl=FIST, others_curl=(85, 170)))
    assert gl.classify_pose(point.landmarks, cal.extend_ratio) == gl.POSE_POINT
    assert gl.classify_pose(fist.landmarks, cal.extend_ratio) == gl.POSE_FIST
    m, c = gl.GestureMapper(calibration=cal), Clock()                 # 手勢處理（左右手）用校正後的門檻
    c.run(m, [relaxed], 10)
    assert m.right.pose == gl.POSE_OPEN


def test_calibration_adult_extend_ratio_stays_near_default():
    """一般大人的手：校正出來的門檻跟原本的 1.15 差不多（不會改變原本的手感）"""
    cal = gl.Calibration()
    sess = gl.CalibrationSession(cal, "3d", prep_sec=0.1, capture_sec=0.4)
    _run_calib(sess, lambda s: right() if s.step == 0 else right(curl=FIST, thumb=(1.0, 1.0)))
    assert all(abs(v - gl.EXTEND_RATIO) < 0.05 for v in cal.extend_ratio), cal.extend_ratio


def test_calibration_extend_ratio_save_load(tmp_path):
    import json
    cal = gl.Calibration()
    cal.extend_ratio = [1.05, 1.08, 1.10, 1.12]
    path = str(tmp_path / "c.json")
    cal.save(path)
    assert gl.Calibration.load(path).extend_ratio == [1.05, 1.08, 1.10, 1.12]
    with open(path, "w", encoding="utf-8") as f:                     # 舊的校正檔沒有這一項：用預設值
        json.dump({"ranges": {}, "breadth_ratio": {"2d": 0.7}}, f)
    assert gl.Calibration.load(path).extend_ratio == [gl.EXTEND_RATIO] * 4


# ------------------------------------------------------------
# 比中指提示
# ------------------------------------------------------------
def rude(center=RIGHT_C, label="Right"):
    return hg.synthetic_hand(center, 110.0, curl={"A": (85, 170)}, others_curl=(85, 170), label=label)


def test_middle_finger_shape_only_matches_middle_finger():
    assert gl.is_middle_finger(rude().landmarks)
    for hand in (right(), right(curl=FIST, others_curl=(85, 170)), left_point(), left_fist(), left_open(),
                 right(curl={"A": (85, 170), "B": (0, 0)}, others_curl=(0, 0))):    # 只彎食指（夾爪 A）不算
        assert not gl.is_middle_finger(hand.landmarks)


def test_middle_finger_warning_after_hold_then_lingers():
    m, c = gl.GestureMapper(), Clock()
    assert not c.run(m, [rude()], int(0.4 / DT)).rude                # 還沒滿 0.5 秒
    assert c.run(m, [rude()], int(0.2 / DT)).rude
    assert c.run(m, [right()], int(1.8 / DT)).rude                   # 手放下：再留一下
    assert not c.run(m, [right()], int(0.4 / DT)).rude


def test_middle_finger_warning_any_hand_and_flaky_detection():
    m, c = gl.GestureMapper(), Clock()
    left_rude = rude(LEFT_C, "Left")
    for _ in range(int(1.1 / DT / 4)):                               # 左手、偵測斷斷續續（每次斷 < 0.3 秒）
        c.run(m, [right(), left_rude], 2)
        out = c.run(m, [right()], 2)
    assert c.run(m, [right(), left_rude], 1).rude
    m, c = gl.GestureMapper(), Clock()                               # 第三隻手（沒分配到左右手）也算
    out = c.run(m, [right(), left_open(), rude((640, 150), "")], int(1.1 / DT))
    assert out.rude
    m, c = gl.GestureMapper(), Clock()                               # 斷超過 0.3 秒：重新計時
    c.run(m, [rude()], int(0.35 / DT))                               # 加起來 0.7 秒，但中間斷了 0.5 秒
    c.run(m, [], int(0.5 / DT))
    assert not c.run(m, [rude()], int(0.35 / DT)).rude


# ------------------------------------------------------------
# 手太遠提示
# ------------------------------------------------------------
def test_too_far_warning_when_hand_is_small():
    m, c = gl.GestureMapper(), Clock()
    out = c.run(m, [right(scale=110.0)], 20)                         # 110 px / 1280 ≈ 8.6%：正常
    assert not out.too_far
    out = c.run(m, [right(scale=45.0)], 3)                           # 45 px ≈ 3.5%：幾次偵測才提示（去抖）
    assert not out.too_far
    out = c.run(m, [right(scale=45.0)], 5)
    assert out.too_far
    out = c.run(m, [right(scale=54.0)], 5)                           # 54 px ≈ 4.2%，介於兩個門檻之間：維持提示（不會一直閃）
    assert out.too_far
    out = c.run(m, [right(scale=110.0)], 1)                          # 靠近了：馬上取消
    assert not out.too_far


def test_too_far_warning_survives_flaky_detection_and_hand_loss():
    m, c = gl.GestureMapper(), Clock()
    small = [right(scale=45.0)]
    for _ in range(6):                                               # 太遠時偵測斷斷續續：照樣累積
        c.run(m, small, 1)
        out = c.run(m, [], 2)
    assert out.too_far
    out = c.run(m, [], int(4.0 / DT))                                # 手不見了：提示多留幾秒
    assert out.too_far
    out = c.run(m, [], int(1.5 / DT))                                # 超過 far_hold_sec：取消
    assert not out.too_far


def test_too_far_warning_also_for_left_hand():
    m, c = gl.GestureMapper(), Clock()
    out = c.run(m, [right(), hg.synthetic_hand(LEFT_C, 45.0, label="Left")], 10)
    assert out.too_far


def test_tutorial_hint_when_too_far():
    tut = _load("mm_gripper_tutorial", "tutorial.py")
    t = tut.Tutorial()
    t.start()
    t.update(False, None, 0.0, too_far=True)
    assert "靠近" in t.view()["hint"]
    t.update(False, None, 0.1, too_far=False)
    assert "靠近" not in t.view()["hint"]


def json_dump(cal):
    import json
    return json.dumps(cal.to_json(), sort_keys=True, default=list)


# ------------------------------------------------------------
# 錄影
# ------------------------------------------------------------
def test_video_recorder_roundtrip(tmp_path):
    cv2 = pytest.importorskip("cv2")
    cs = _load("mm_gripper_camera_source", "camera_source.py")
    rec = cs.VideoRecorder(fps=30.0, out_dir=str(tmp_path))
    rec.start(100.0)
    for i in range(20):
        frame = np.full((72, 128, 3), i * 10, np.uint8)
        rec.write(frame, 100.0 + i / 30)
    path = rec.stop()
    cap = cv2.VideoCapture(path)
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    rows = open(path[:-4] + ".csv").read().strip().splitlines()
    assert n == 20 and len(rows) == 21 and rows[0] == "frame,t,cam_fid"
    assert float(rows[-1].split(",")[1]) == pytest.approx(19 / 30, abs=1e-3)


def test_camera_reconnects_after_read_failures_and_finds_replugged_usb(monkeypatch):
    pytest.importorskip("cv2")
    cs = _load("mm_gripper_camera_source", "camera_source.py")
    frame = np.zeros((4, 4, 3), np.uint8)

    class Cap:
        def __init__(self, path, frames):
            self.path, self.frames = path, frames

        def isOpened(self):
            return True

        def read(self):
            return (True, frame) if self.frames else (False, None)

        def release(self):
            pass

    opened = []
    monkeypatch.setattr(cs, "find_usb_webcam", lambda: "/dev/video2")   # 拔插後換成 video2
    cam = cs.CameraSource("/dev/video0")
    cam.spec, cam.source, cam.RECONNECT_SEC = "usb", "/dev/video0", 0.05
    cam._cap = Cap("/dev/video0", False)                            # 原本那台讀不到畫面

    def fake_open():
        opened.append(cam.source)
        return Cap(cam.source, True)

    monkeypatch.setattr(cam, "_open", fake_open)
    monkeypatch.setattr(cs.time, "sleep", lambda s: None)
    published = []
    monkeypatch.setattr(cam, "_publish", lambda f: (published.append(f), setattr(cam, "_running", False)))
    cam._running = True
    cam._loop()
    assert opened == ["/dev/video2"] and len(published) == 1


# ------------------------------------------------------------
# 相機檢查工具 / MJPEG 讀取
# ------------------------------------------------------------
def test_camera_check_stats_counts_stalls(monkeypatch):
    pytest.importorskip("cv2")
    # camera_check 用名稱 import camera_source；mm_class 也有同名檔案，先換成 mm_gripper 這份
    monkeypatch.setitem(sys.modules, "camera_source", _load("mm_gripper_camera_source", "camera_source.py"))
    cc = _load("mm_gripper_camera_check", "camera_check.py")
    t = list(np.arange(0, 3, 1 / 30)) + list(3.8 + np.arange(0, 2, 1 / 30))      # 中間卡 0.8 秒
    s = cc.stats(t, 6.0)
    assert s["big"] == 1 and s["pause"] == 1 and s["release"] == 0
    assert s["max_s"] == pytest.approx(0.8 + 1 / 30, abs=0.01)
    assert s["med_ms"] == pytest.approx(1000 / 30, abs=1)


def test_mjpeg_reader_decodes_latest_frame():
    cv2 = pytest.importorskip("cv2")
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    jpgs = [cv2.imencode(".jpg", np.full((48, 64, 3), v, np.uint8))[1].tobytes() for v in (40, 200)]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace;boundary=--b")
            self.end_headers()
            try:
                for k in range(200):
                    j = jpgs[k % 2]
                    self.wfile.write(b"--b\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n")
                    import time as _t
                    _t.sleep(0.01)
            except (BrokenPipeError, ConnectionResetError):
                pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    cs = _load("mm_gripper_camera_source", "camera_source.py")
    cam = cs.CameraSource(f"http://127.0.0.1:{srv.server_address[1]}/video", reader="mjpeg").start(timeout=3.0)
    try:
        import time as _t
        _t.sleep(0.3)
        fid, frame = cam.read()
        assert cam.reader == "mjpeg" and fid >= 5 and frame.shape == (48, 64, 3)
        assert len(cam.arrivals) == fid
    finally:
        cam.stop()
        srv.shutdown()


def test_recorder_writes_camera_frame_id(tmp_path):
    pytest.importorskip("cv2")
    cs = _load("mm_gripper_camera_source", "camera_source.py")
    rec = cs.VideoRecorder(out_dir=str(tmp_path))
    rec.start(0.0)
    for i, fid in enumerate((10, 11, 13)):
        rec.write(np.zeros((16, 16, 3), np.uint8), i / 30, fid)
    path = rec.stop()
    rows = open(path[:-4] + ".csv").read().strip().splitlines()
    assert rows[0] == "frame,t,cam_fid" and [r.split(",")[2] for r in rows[1:]] == ["10", "11", "13"]


# ------------------------------------------------------------
# 簡單夾爪模式（給小朋友：握拳 = 夾、張開 = 放）
# ------------------------------------------------------------
def test_simple_grip_mode_is_binary_with_hysteresis():
    m, c = gl.GestureMapper(gl.MapperConfig(grip_mode="simple")), Clock()
    out = c.run(m, [right()], 20)
    assert all(np.allclose(out.grip[j], 0) for j in "ABC")
    out = c.run(m, [right(curl=FIST, thumb=(1.0, 1.0))], 20)            # 握拳 -> 三爪一起夾
    assert m.right.grip_closed and all(np.allclose(out.grip[j], [1.0, 0.5]) for j in "ABC")
    half = {"A": (45, 80), "B": (45, 80)}                               # 半彎：還在緩衝區，維持「夾」
    out = c.run(m, [right(curl=half, others_curl=(85, 170))], 20)
    assert m.right.grip_closed
    out = c.run(m, [right()], 20)                                       # 張開 -> 放
    assert not m.right.grip_closed and all(np.allclose(out.grip[j], 0) for j in "ABC")
    out = c.run(m, [right(curl=half, others_curl=(0, 0))], 20)           # 從張開半彎：不會誤夾
    assert not m.right.grip_closed


def test_simple_grip_open_key_resets_state():
    m, c = gl.GestureMapper(gl.MapperConfig(grip_mode="simple")), Clock()
    c.run(m, [right(curl=FIST, thumb=(1.0, 1.0))], 20)
    out = c.run(m, [], 20)                                              # 手不見了：維持夾住
    assert m.right.grip_closed and np.allclose(out.grip["A"], [1.0, 0.5])
    m.open_gripper()
    out = c.run(m, [], 1)
    assert not m.right.grip_closed and np.allclose(out.grip["A"], 0)


# ------------------------------------------------------------
# 單手模式：右手在畫面裡就跟著動，移出畫面再放回來 = 重新起算
# ------------------------------------------------------------
def test_one_hand_mode_follows_without_left_fist():
    m, c = gl.GestureMapper(gl.MapperConfig(clutch_mode="one_hand")), Clock()
    out = c.run(m, [right()], 30)                                        # 不用左手
    assert out.clutch and out.clutch_id == 1 and np.allclose(out.hand, 0, atol=1e-3)
    out = c.run(m, [right(center=(1000, 380))], 40)
    assert out.hand[0] > 0.05
    out = c.run(m, [], 20)                                               # 移出畫面（超過寬限）-> 停住
    assert not out.clutch
    out = c.run(m, [right(center=(880, 380))], 15)                       # 放回來：新的起點，手臂不會跳
    assert out.clutch and out.clutch_id == 2 and np.allclose(out.hand, 0, atol=1e-3)
    assert not out.waiting_right


def test_one_hand_mode_ignores_left_hand_pose():
    m, c = gl.GestureMapper(gl.MapperConfig(clutch_mode="one_hand")), Clock()
    out = c.run(m, [right(), left_open()], 30)
    assert out.clutch                                                    # 左手張開也照樣跟


# ------------------------------------------------------------
# 預設位置：手離開畫面再回來，要先放回右邊中間 / 左邊中間才重新生效
# ------------------------------------------------------------
def test_right_hand_must_return_to_home_zone():
    m, c = gl.GestureMapper(gl.MapperConfig(clutch_mode="one_hand")), Clock()
    home, radius = m.home_px("right", W, H)
    assert home[0] > W / 2 and home[1] == pytest.approx(H / 2)             # 右邊中間
    edge = (W - 60, 150)
    out = c.run(m, [right(center=edge)], 20)                               # 從右上角進畫面：還不跟
    assert not out.clutch and not m.right.ready
    out = c.run(m, [right(center=tuple(home))], 40)                        # 放到圓圈裡：從這裡起算
    assert out.clutch and out.clutch_id == 1 and np.allclose(out.hand, 0, atol=0.03)
    c.run(m, [right(center=(home[0] + 120, home[1] - 80))], 20)            # 之後可以移到圓圈外面，照樣跟
    out = c.run(m, [right(center=(home[0] + 240, home[1] - 160))], 40)
    assert np.linalg.norm(np.array([240, -160])) > radius
    assert out.clutch and out.clutch_id == 1 and out.hand[0] > 0.05 and out.hand[1] > 0.05
    c.run(m, [], 20)                                                       # 離開畫面
    out = c.run(m, [right(center=edge)], 20)                               # 從邊緣回來：又要先回圓圈
    assert not out.clutch and not m.right.ready
    out = c.run(m, [right(center=tuple(home))], 40)
    assert out.clutch and out.clutch_id == 2 and np.allclose(out.hand, 0, atol=0.03)


def test_gripper_follows_fingers_before_home_zone():
    m, c = gl.GestureMapper(gl.MapperConfig(clutch_mode="one_hand")), Clock()
    out = c.run(m, [right(center=(W - 60, 150), curl=FIST, thumb=(1.0, 1.0))], 30)
    assert not out.clutch and out.grip["A"][0] > 0.8                       # 手臂還沒跟，夾爪照樣跟手指


def test_left_hand_must_return_to_home_zone():
    m, c = gl.GestureMapper(), Clock()
    home, _ = m.home_px("left", W, H)
    assert home[0] < W / 2 and home[1] == pytest.approx(H / 2)             # 左邊中間
    corner = (80, 620)
    out = c.run(m, [right(), left_fist(center=corner)], 20)                # 左手從角落進來握拳：不算
    assert not out.clutch and m.left.mode == gl.LEFT_IDLE
    out = c.run(m, [right(), left_fist(center=tuple(home))], 20)           # 回到左邊中間：開始算
    assert out.clutch
    c.run(m, [right()], 20)                                                # 左手離開
    out = c.run(m, [right(), left_point(center=corner)], 20)               # 比食指進來：視角不會亂轉
    assert out.cam_orbit == 0 and out.cam_zoom == 0
    c.run(m, [right(), left_point(center=tuple(home))], 10)                # 回到左邊中間，搖桿中心就在這裡
    out = c.run(m, [right(), left_point(center=(home[0] + 150, home[1]))], 40)
    assert out.cam_orbit > 0.5


def test_home_zone_can_be_disabled():
    m, c = gl.GestureMapper(gl.MapperConfig(clutch_mode="one_hand", home_zone=False)), Clock()
    out = c.run(m, [right(center=(W - 60, 150))], 10)
    assert out.clutch


def test_passing_through_home_zone_is_not_enough():
    """只是路過圓圈不算，要停一下（home_dwell_sec）才重新開始跟"""
    cfg = gl.MapperConfig(clutch_mode="one_hand")
    m, c = gl.GestureMapper(cfg), Clock()
    home, _ = m.home_px("right", W, H)
    c.run(m, [right(center=(W - 60, 150))], 10)
    out = c.run(m, [right(center=tuple(home))], 3)                         # 3 幀 = 0.1 秒
    assert not out.clutch and 0 < m.right.dwell < 1
    out = c.run(m, [right(center=(W - 60, 150))], 20)                      # 又離開圓圈：進度歸零
    assert not out.clutch and m.right.dwell == 0
    out = c.run(m, [right(center=tuple(home))], int(cfg.home_dwell_sec / DT) + 3)
    assert out.clutch


# ------------------------------------------------------------
# 畫面上超過兩隻手（旁邊的人、誤偵測）
# ------------------------------------------------------------
def _scored(hand, score):
    hand.score = score
    return hand


def test_extra_hands_do_not_steal_tracked_hand():
    """正在控制的右手分數最低，另外兩隻別人的手分數比較高：照樣跟自己的右手"""
    m, c = gl.GestureMapper(gl.MapperConfig(clutch_mode="one_hand")), Clock()
    c.run(m, [right()], 30)
    others = [_scored(right(center=(1150, 600)), 0.99), _scored(left_open(center=(150, 600)), 0.98)]
    for k in range(40):
        mine = _scored(right(center=(RIGHT_C[0] + 3 * k, RIGHT_C[1])), 0.6)
        out = c.run(m, others + [mine], 1)
        assert out.clutch and out.clutch_id == 1
        assert abs(m.right.landmarks[0][0] - mine.landmarks[0][0]) < 1e-6
    assert out.hand[0] > 0.01 and not m.left.ready                         # 別人的左手沒到左邊圓圈：不算


def test_other_hand_cannot_take_over_when_tracked_hand_leaves():
    """右手離開畫面時，畫面上別的手不能頂替它繼續控制手臂；右手回來也要先回到預設位置"""
    m, c = gl.GestureMapper(gl.MapperConfig(clutch_mode="one_hand")), Clock()
    home, _ = m.home_px("right", W, H)
    c.run(m, [right()], 30)
    other = right(center=(1180, 620))                                      # 別人的手，在右半邊
    out = c.run(m, [other], 20)
    assert not out.clutch and not m.right.ready
    out = c.run(m, [other, right(center=(700, 650))], 20)                  # 自己的手從下面回來，還沒到圓圈
    assert not out.clutch
    out = c.run(m, [other, right(center=tuple(home))], 20)                 # 回到圓圈：挑的是圓圈裡那一隻
    assert out.clutch and np.linalg.norm(m.right.palm_px - home) < 30


def test_bystander_hand_does_not_block_home_zone():
    """別人的手先出現在右半邊（不在圓圈裡），自己的手之後進圓圈：照樣能開始"""
    m, c = gl.GestureMapper(gl.MapperConfig(clutch_mode="one_hand")), Clock()
    home, _ = m.home_px("right", W, H)
    other = _scored(right(center=(1180, 620)), 0.99)
    out = c.run(m, [other], 30)
    assert not out.clutch
    out = c.run(m, [other, _scored(right(center=tuple(home)), 0.6)], 20)
    assert out.clutch and np.linalg.norm(m.right.palm_px - home) < 30


def test_duplicate_detection_of_same_hand_is_merged():
    h1, h2 = _scored(right(), 0.9), _scored(right(center=(RIGHT_C[0] + 10, RIGHT_C[1] + 5)), 0.8)
    out = gl.assign_hands([h1, h2], W, "track", {})
    assert out["right"] is h1 and out["left"] is None


def test_tracked_hand_outside_gate_is_lost_not_swapped():
    prev = {"right": np.array([900.0, 380.0]), "left": None}
    far = right(center=(400, 380))                                         # 離上一幀 500 px：不是同一隻手
    out = gl.assign_hands([far], W, "track", prev)
    assert out["right"] is None


# ------------------------------------------------------------
# 專業模式的參數面板（tuning.py）
# ------------------------------------------------------------
def test_tuning_adjusts_local_params_and_persists(tmp_path):
    path = str(tmp_path / "tuning.json")
    t = tuning.Tuning(path)
    assert t.mode == tuning.MODE_PLAY and t.values == {}
    cfg = gl.MapperConfig(clutch_mode="one_hand")
    m, c = gl.GestureMapper(cfg), Clock()
    c.run(m, [right()], 30)
    c.run(m, [right(center=(1000, 380))], 30)
    cid = m.clutch_id
    assert t.adjust("gain_xy", -1, cfg, m) == pytest.approx(0.65) and cfg.gain_xy == pytest.approx(0.65)
    assert m.clutch_id == cid + 1                                   # 改靈敏度會重新定錨，手臂不會跳
    assert t.adjust("home_radius", +1, cfg, m) == pytest.approx(0.18) and cfg.home_radius == pytest.approx(0.18)
    t.set_mode(tuning.MODE_PRO)
    t2 = tuning.Tuning(path)                                        # 重新啟動：模式和參數都還在
    cfg2 = gl.MapperConfig()
    t2.apply_local(cfg2)
    assert t2.mode == tuning.MODE_PRO and cfg2.gain_xy == pytest.approx(0.65) and cfg2.home_radius == pytest.approx(0.18)
    assert cfg2.gain_depth == gl.MapperConfig().gain_depth          # 沒調過的維持預設


def test_tuning_clamps_to_range():
    t, cfg = tuning.Tuning(path=None), gl.MapperConfig()
    for _ in range(100):
        t.adjust("home_dwell_sec", -1, cfg)
    assert cfg.home_dwell_sec == 0.0
    for _ in range(100):
        t.adjust("gain_depth", +1, cfg)
    assert cfg.gain_depth == pytest.approx(tuning.BY_KEY["gain_depth"].hi)


def test_tuning_isaac_params_follow_telemetry():
    t, cfg = tuning.Tuning(path=None), gl.MapperConfig()
    assert t.value("assist_radius", cfg) is None and t.adjust("assist_radius", +1, cfg) is None   # 沒連線：不能調
    assert t.isaac_params() == {}
    telem = {"params": {"assist_radius": 0.09, "max_speed": 0.3}, "param_defaults": {"assist_radius": 0.09, "max_speed": 0.3}}
    assert t.adjust("assist_radius", -1, cfg, telem=telem) == pytest.approx(0.08)
    assert t.isaac_params() == {"assist_radius": pytest.approx(0.08)}                              # 隨封包送給 Isaac
    msg = proto.decode(proto.encode(proto.make_cmd(1, 2, False, 0, np.zeros(3), None, params=t.isaac_params())))
    assert msg["params"]["assist_radius"] == pytest.approx(0.08)
    assert "params" not in proto.make_cmd(1, 2, False, 0, np.zeros(3), None)
    rows = dict((k, (text, ok)) for k, _, text, ok, _ in t.rows(cfg, telem))
    assert rows["assist_radius"] == ("9 cm", True) and rows["assist_close"] == ("—", False)
    assert rows["arm_mode"] == ("搖桿（越遠越快）", True) and rows["rate_speed"] == ("18 cm/s", True)
    assert "gain_xy" not in rows                                            # 搖桿模式不顯示位置對應的倍率
    cfg.arm_mode = "position"
    rows = dict((k, (text, ok)) for k, _, text, ok, _ in t.rows(cfg, telem))
    assert rows["gain_xy"] == ("×0.70", True) and "rate_speed" not in rows
    t.adjust("gain_xy", +1, cfg)
    t.reset(cfg, gl.MapperConfig(), telem=telem)                                                   # 恢復預設值
    assert cfg.gain_xy == gl.MapperConfig().gain_xy and t.isaac_params()["assist_radius"] == pytest.approx(0.09)


def test_set_gain_clamps():
    m = gl.GestureMapper()
    m.set_gain(gain_xy=99.0, gain_depth=0.0)
    assert m.cfg.gain_xy == m.cfg.gain_range[1] and m.cfg.gain_depth == m.cfg.gain_range[0]


# ------------------------------------------------------------
# 搖桿模式（預設）：手離起點越遠，手臂移得越快；回到起點附近就停
# ------------------------------------------------------------
def _rate_mapper(**kw):
    cfg = gl.MapperConfig(clutch_mode="one_hand", pos_min_cutoff=50.0, size_min_cutoff=50.0, **kw)
    return gl.GestureMapper(cfg), Clock()


def test_rate_mode_is_default_and_moves_while_held_off_center():
    assert gl.MapperConfig().arm_mode == "rate"
    m, c = _rate_mapper()
    out = c.run(m, [right()], 30)
    assert out.clutch and np.allclose(out.hand, 0, atol=1e-6)               # 停在起點：不動
    z = m.anchor[2]
    f = hg.focal_px(W, m.cfg.hfov_deg)
    dx = int(round(0.08 * f / z))                                          # 手往右 8 cm（死區 3.5 cm、推到底 12 cm）
    c.run(m, [right(center=(RIGHT_C[0] + dx, RIGHT_C[1]))], 5)
    h1 = c.run(m, [right(center=(RIGHT_C[0] + dx, RIGHT_C[1]))], 1).hand.copy()
    out = c.run(m, [right(center=(RIGHT_C[0] + dx, RIGHT_C[1]))], 30)      # 手停在右邊 1 秒：手臂一直往右
    speed = (out.hand[0] - h1[0]) / (30 * DT)
    dz = m.cfg.rate_deadzone_m
    off = (m.right.pos_cam - m.anchor)[0]                                 # 8 cm 再扣掉位置的防抖死區
    assert off == pytest.approx(0.08 - m.cfg.deadband_xy_m, abs=0.004)
    expected = ((off - dz) / (m.cfg.rate_full_m - dz)) ** m.cfg.rate_expo * m.cfg.rate_speed
    assert speed == pytest.approx(expected, rel=0.15) and out.arm_vel[0] > 0 and out.arm_rate
    assert abs(out.hand[1]) < 1e-6 and abs(out.hand[2]) < 1e-6              # 只往右，不會順便往上 / 往前
    held = out.hand.copy()
    out = c.run(m, [right()], 30)                                          # 手回到起點：停
    assert np.allclose(out.arm_vel, 0) and out.hand[0] == pytest.approx(held[0], abs=0.01)


def test_rate_mode_moves_down_and_back_up_without_leaving_frame():
    """手往下推 -> 手臂一直往下；手放回中間再往上推 -> 手臂一直往上，不用把手移出畫面重來"""
    m, c = _rate_mapper()
    c.run(m, [right()], 30)
    cid = m.clutch_id
    down = c.run(m, [right(center=(RIGHT_C[0], RIGHT_C[1] + 160))], 60).hand[1]
    assert down < -0.1
    c.run(m, [right()], 10)
    up = c.run(m, [right(center=(RIGHT_C[0], RIGHT_C[1] - 160))], 120).hand[1]
    assert up > -down * 0.5 and m.clutch_id == cid                         # 同一次離合裡就拉回上面了


def test_rate_mode_deadzone_ignores_small_motion():
    m, c = _rate_mapper()
    c.run(m, [right()], 30)
    outs = [c.run(m, [right(center=(RIGHT_C[0] + (15 if k % 2 else -15), RIGHT_C[1] + 10))], 1) for k in range(60)]
    assert all(np.allclose(o.arm_vel, 0) for o in outs) and np.allclose(outs[-1].hand, 0)


def test_rate_mode_depth_has_wider_buffer():
    """前後另外有緩衝：手前後晃 4 cm 以內手臂不動，推 16 cm 才是最快（左右上下 10 cm 就最快）"""
    m = gl.GestureMapper()
    for dz in (0.03, -0.035):
        assert np.allclose(m.rate_offset(np.array([0.0, 0.0, dz])), 0)
    assert m.rate_offset(np.array([0.0, 0.0, -0.10]))[2] > 0                 # 手靠近鏡頭 = 往前
    assert m.rate_offset(np.array([0.0, 0.0, -0.16]))[2] == pytest.approx(1.0)
    assert m.rate_offset(np.array([0.0, 0.0, -0.12]))[2] < 1.0


def test_rate_mode_restarts_from_zero_after_reentry():
    m, c = _rate_mapper()
    home, _ = m.home_px("right", W, H)
    c.run(m, [right(center=tuple(home))], 30)
    out = c.run(m, [right(center=(home[0], home[1] + 150))], 40)
    assert out.hand[1] < -0.05
    c.run(m, [], 20)                                                       # 往下離開畫面
    out = c.run(m, [right(center=tuple(home))], 15)                        # 回到圓圈：新的起點，從 0 開始
    assert out.clutch and out.clutch_id == 2 and np.allclose(out.hand, 0, atol=1e-6)


def test_switching_arm_mode_reanchors():
    m, c = _rate_mapper()
    t = tuning.Tuning(path=None)
    c.run(m, [right()], 30)
    c.run(m, [right(center=(RIGHT_C[0] + 150, RIGHT_C[1]))], 30)
    cid = m.clutch_id
    assert t.adjust("arm_mode", +1, m.cfg, m) == "position" and m.cfg.arm_mode == "position"
    out = c.run(m, [right(center=(RIGHT_C[0] + 150, RIGHT_C[1]))], 1)
    assert m.clutch_id == cid + 1 and np.allclose(out.hand, 0, atol=1e-6)  # 換方式時手臂不會跳
    assert t.adjust("arm_mode", +1, m.cfg, m) == "rate"


# ------------------------------------------------------------
# 握 / 放的時候手臂停住；握拳一定夾得住
# ------------------------------------------------------------
def _fist_shrinking(k, n, scale0=110.0, scale1=94.0):
    """n 幀內從張開握成拳，手掌估計同時縮小（錄影實測：握拳時手掌估計縮 15%，等於手往後退十幾公分）"""
    f = min(k / n, 1.0)
    curl = {"A": (85 * f, 170 * f), "B": (85 * f, 170 * f)}
    return right(scale=scale0 + (scale1 - scale0) * f, curl=curl, others_curl=(85 * f, 170 * f))


def _grab_motion(**kw):
    m, c = _rate_mapper(**kw)
    c.run(m, [right()], 30)
    m.anchor0 = m.anchor.copy()
    moved = 0.0
    for k in range(40):                                  # 握拳（約 0.3 秒）之後握著不動 1 秒
        out = c.run(m, [_fist_shrinking(k, 10)], 1)
        moved = max(moved, float(np.linalg.norm(out.arm_vel)))
    return m, out, moved


def test_arm_stays_still_while_closing_fist():
    m, out, moved = _grab_motion()
    assert out.clutch and moved == 0.0 and np.allclose(out.arm_vel, 0)     # 握的時候、握完都不動
    assert out.grasp >= m.cfg.fist_grasp and m.right.pose == gl.POSE_FIST
    assert np.array_equal(m.anchor, m.anchor0)                              # 起點不跟著手動
    _, _, moved = _grab_motion(grip_freeze_sec=0.0)                         # 沒有停住：手掌變小 = 手往後退 -> 手臂跑掉
    assert moved > 0.01


def test_freeze_ends_and_arm_follows_again():
    m, c = _rate_mapper()
    c.run(m, [right()], 30)
    c.run(m, [_fist_shrinking(10, 10)], 3)
    assert m.frozen
    c.run(m, [_fist_shrinking(10, 10)], int(m.cfg.grip_freeze_sec / DT) + 2)
    assert not m.frozen
    z = m.right.pos_cam[2]
    dx = int(round(0.09 * hg.focal_px(W, m.cfg.hfov_deg) / z))
    out = c.run(m, [right(center=(RIGHT_C[0] + dx, RIGHT_C[1]), scale=94.0, curl=FIST, others_curl=(85, 170))], 10)
    assert out.arm_vel[0] > 0 and out.grasp >= m.cfg.fist_grasp           # 握著往右推：手臂帶著東西往右


def test_opening_again_returns_to_same_origin_and_stays_still():
    """握拳再張開（手沒移動）：起點都沒變，張開後手臂也不動；再握一次一樣補回握拳的偏移"""
    m, out, _ = _grab_motion()
    c = Clock()
    c.t = 70 * DT                                                         # 接著 _grab_motion 的時間
    moved = 0.0
    for _ in range(2):
        for k in range(40):
            out = c.run(m, [_fist_shrinking(max(10 - k, 0), 10)], 1)        # 張開
            moved = max(moved, float(np.linalg.norm(out.arm_vel)))
        for k in range(40):
            out = c.run(m, [_fist_shrinking(k, 10)], 1)                     # 再握
            moved = max(moved, float(np.linalg.norm(out.arm_vel)))
    assert out.clutch and moved == 0.0 and np.array_equal(m.anchor, m.anchor0)


def test_fist_pose_counts_as_grasp_even_if_fingers_read_loose():
    """校正時握很緊（彎曲度範圍很大），玩的時候輕輕握：手指彎曲度不到一半，判斷成握拳就照樣算夾；
    夾爪還是照手指彎（不會因為握拳就合到底）"""
    cal = gl.Calibration()
    for j in ("A", "B"):
        cal.ranges["3d"][j] = [(r[0], r[0] + 3.0 * (r[1] - r[0])) for r in cal.ranges["3d"][j]]
    m, c = gl.GestureMapper(gl.MapperConfig(clutch_mode="one_hand"), cal), Clock()
    out = c.run(m, [right(curl=FIST, others_curl=(85, 170))], 20)
    assert m.finger_curl() < 0.5 and m.right.pose == gl.POSE_FIST and out.grasp >= m.cfg.fist_grasp
    assert out.grip["A"][0] < 0.5
    out = c.run(m, [right()], 20)
    assert out.grasp < 0.2                                                 # 張開：放掉


def test_rate_full_speed_fits_inside_the_frame():
    """坐得近（手掌大）：上下推到底不用把手移出畫面（手指 / 手腕還在畫面裡）；坐得遠：跟原本一樣 10 cm 推到底"""
    w, h = 1280, 720
    m = gl.GestureMapper()
    c = m.cfg
    for palm_frac, expect_shorter in ((0.30, True), (0.12, False)):     # 手掌長 = 畫面高的 30%（很近）/ 12%（遠）
        s = palm_frac * h
        m.right.palm_size = s
        m.anchor_px = np.array([0.70 * w, 0.50 * h])                     # 起點 = 右邊圓圈中心
        room = m.rate_room(w, h)
        m_per_px = c.palm_m / s
        for sign, edge in ((1, c.rate_edge_top), (-1, c.rate_edge_bottom)):
            full = room[(1, sign)]
            palm_y = 0.5 * h - sign * full / m_per_px                    # 推到底時手掌中心在畫面的哪裡
            assert edge * s - 1 <= palm_y <= h - edge * s + 1, (palm_frac, sign, palm_y)
            assert m.rate_offset(np.array([0.0, -sign * full, 0.0]), room)[1] == pytest.approx(sign * 1.0)
            assert (full < c.rate_full_m) == expect_shorter
        assert room[(1, 1)] >= c.rate_deadzone_m + c.rate_min_span_m - 1e-9
    m.cfg.rate_fit_frame = False
    assert m.rate_room(w, h) == {}


def _telem(z, tz, limit=False):
    return {"tcp": [0.5, 0.0, z], "target": [0.5, 0.0, tz], "limit": [False, False, limit],
            "ws_min": [0.25, -0.45, 0.127], "ws_max": [0.75, 0.45, 0.5], "slow": 1.0, "attached": None}


def test_vertical_stuck_monitor_reports_the_reason():
    mon = gl.VerticalStuckMonitor()
    msgs = [mon.update(t / 30, True, -0.06, 0.025, -0.1, False, _telem(0.30, 0.33)) for t in range(40)]
    msg = [m for m in msgs if m]
    assert len(msg) == 1 and "沒跟上" in msg[0] and "往下" in msg[0], msg            # 目標在下面 3 cm、手臂沒動
    mon = gl.VerticalStuckMonitor()
    msg = [m for m in (mon.update(t / 30, True, 0.06, 0.025, 0.0, True, _telem(0.30, 0.30)) for t in range(40)) if m]
    assert msg and "速度是 0" in msg[0]                                              # 握 / 放的停頓
    mon = gl.VerticalStuckMonitor()
    msg = [m for m in (mon.update(t / 30, True, 0.06, 0.025, 0.1, False, _telem(0.30, 0.30, True)) for t in range(40)) if m]
    assert msg and "邊界" in msg[0]
    mon = gl.VerticalStuckMonitor()
    msg = [m for m in (mon.update(t / 30, True, 0.06, 0.025, 0.1, False, _telem(0.499, 0.5)) for t in range(40)) if m]
    assert msg and "正常" in msg[0]                                                  # 已經到最高


def test_vertical_stuck_monitor_quiet_when_arm_moves_or_hand_centered():
    mon = gl.VerticalStuckMonitor()
    assert not any(mon.update(t / 30, True, -0.06, 0.025, -0.1, False, _telem(0.30 - t * 0.004, 0.29 - t * 0.004))
                   for t in range(90))                                                # 手臂一直往下走
    assert not any(mon.update(t / 30, True, 0.01, 0.025, 0.0, False, _telem(0.30, 0.30)) for t in range(90))   # 死區內
    assert not any(mon.update(t / 30, False, -0.06, 0.025, 0.0, False, _telem(0.30, 0.30)) for t in range(90))  # 沒握離合
