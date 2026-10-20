# 離線測試 python/mm_class/gesture_logic.py（只需要 numpy，不需要相機 / mediapipe / Isaac Sim）
#   python -m pytest tests/test_mm_gesture_logic.py -q
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python", "mm_class"))

import gesture_logic as gl  # noqa: E402
import mm_protocol as proto  # noqa: E402

W, H = 1280, 720
CFG = gl.MapperConfig()


def arm_center():
    c = CFG.arm
    return np.array([c.center[0] * W, c.center[1] * H])


def cam_center():
    c = CFG.camera
    return np.array([c.center[0] * W, c.center[1] * H])


def R(stick):
    return stick.radius * H


def run(mapper, frames, t0=0.0, dt=1 / 30):
    """frames：每幀的 hands list；回傳最後一幀的輸出"""
    out = None
    for i, hands in enumerate(frames):
        out = mapper.update(hands, W, H, t0 + i * dt)
    return out


def hand(center, pose=gl.POSE_FIST, **kw):
    return gl.synthetic_hand(center, pose=pose, **kw)


# ---- 手形判斷 ------------------------------------------------------------
def test_synthetic_hand_poses():
    assert gl.classify_pose(hand((300, 300), gl.POSE_OPEN).landmarks) == gl.POSE_OPEN
    assert gl.classify_pose(hand((300, 300), gl.POSE_FIST).landmarks) == gl.POSE_FIST
    assert gl.classify_pose(hand((300, 300), gl.POSE_POINT).landmarks) == gl.POSE_POINT
    # 手的遠近（大小）不影響判斷
    assert gl.classify_pose(hand((300, 300), gl.POSE_OPEN, scale=20).landmarks) == gl.POSE_OPEN
    assert gl.classify_pose(hand((300, 300), gl.POSE_POINT, scale=150).landmarks) == gl.POSE_POINT


def test_synthetic_hand_palm_center():
    assert np.allclose(gl.palm_center(hand((123, 456)).landmarks), (123, 456))


def _ambiguous_hand(center):
    """食指 + 中指伸直、其他彎：classify_pose 判成 POSE_OTHER（例如拳頭轉了個角度）"""
    lm = hand(center, gl.POSE_OPEN).landmarks.copy()
    lm[13:21] = hand(center, gl.POSE_FIST).landmarks[13:21]
    return gl.Hand(landmarks=lm)


def test_pose_debouncer_needs_consecutive_frames():
    d = gl.PoseDebouncer(frames=3)
    assert d.update(gl.POSE_FIST) == gl.POSE_OPEN
    assert d.update(gl.POSE_OPEN) == gl.POSE_OPEN          # 被打斷，重新計數
    for _ in range(2):
        assert d.update(gl.POSE_FIST) == gl.POSE_OPEN
    assert d.update(gl.POSE_FIST) == gl.POSE_FIST


# ---- 死區 / 曲線 / 濾波 ---------------------------------------------------
def test_shape_axis():
    assert gl.shape_axis(0.1, 0.2, 1.5) == 0.0
    assert gl.shape_axis(1.0, 0.2, 1.5) == pytest.approx(1.0)
    assert gl.shape_axis(-1.0, 0.2, 1.5) == pytest.approx(-1.0)
    assert gl.shape_axis(5.0, 0.2, 1.5) == pytest.approx(1.0)
    assert 0 < gl.shape_axis(0.5, 0.2, 1.5) < 0.5


def test_shape_radial_keeps_direction_and_caps_magnitude():
    v = gl.shape_radial(np.array([3.0, 4.0]), 0.1, 1.0)
    assert np.linalg.norm(v) == pytest.approx(1.0)
    assert v[1] / v[0] == pytest.approx(4 / 3)
    assert np.allclose(gl.shape_radial(np.array([0.05, 0.05]), 0.1, 1.0), 0)


def test_one_euro_filter_smooths_jitter():
    f = gl.OneEuroFilter(min_cutoff=1.0, beta=0.0)
    rng = np.random.default_rng(0)
    raw, filt = [], []
    for i in range(200):
        x = np.array([100.0, 100.0]) + rng.normal(0, 3, 2)
        raw.append(x)
        filt.append(f(x, i / 30))
    assert np.std(np.array(filt)[50:], axis=0).max() < 0.5 * np.std(np.array(raw)[50:], axis=0).min()


# ---- 左右手分配 -----------------------------------------------------------
def test_assign_by_side():
    r, l = hand((1000, 400)), hand((200, 400))
    a = gl.assign_hands([l, r], W, "side")
    assert a["right"] is r and a["left"] is l
    a = gl.assign_hands([l], W, "side")
    assert a["right"] is None and a["left"] is l


def test_assign_by_label_falls_back_to_side_on_conflict():
    r, l = hand((1000, 400), label="Right"), hand((200, 400), label="Left")
    a = gl.assign_hands([r, l], W, "label")
    assert a["right"] is r and a["left"] is l
    r2 = hand((1000, 400), label="Left")
    a = gl.assign_hands([r2, l], W, "label")
    assert a["right"] is r2 and a["left"] is l


# ---- 右手：手臂 -----------------------------------------------------------
def test_arm_fist_moves_horizontally():
    c, r = arm_center(), R(CFG.arm)
    cases = {(0, -1): (0, 1), (0, 1): (0, -1), (1, 0): (1, 0), (-1, 0): (-1, 0)}   # 畫面方向 -> (jx, jy)
    for (dx, dy), (ex, ey) in cases.items():
        out = run(gl.GestureMapper(), [[hand(c + np.array([dx, dy]) * r * 1.5)]] * 40)
        assert out.active and out.arm_mode == gl.MODE_HORIZONTAL
        assert out.jx == pytest.approx(ex, abs=1e-3) and out.jy == pytest.approx(ey, abs=1e-3), (dx, dy)
        assert out.jz == 0.0 and out.cam_orbit == 0.0 and out.cam_zoom == 0.0


def test_arm_point_moves_vertically_only():
    c, r = arm_center(), R(CFG.arm)
    for dy, sign in ((-1.5, 1), (1.5, -1)):
        # 食指 + 手往右上：只有升降，左右不作用
        out = run(gl.GestureMapper(), [[hand(c + np.array([r, dy * r]), gl.POSE_POINT)]] * 40)
        assert out.active and out.arm_mode == gl.MODE_VERTICAL
        assert out.jz == pytest.approx(sign, abs=1e-3)
        assert out.jx == 0.0 and out.jy == 0.0


def test_arm_switch_fist_to_point_without_releasing():
    c, r = arm_center(), R(CFG.arm)
    m = gl.GestureMapper()
    out = run(m, [[hand(c + np.array([0, -1.5 * r]))]] * 30)
    assert out.jy > 0.9 and out.jz == 0.0
    out = run(m, [[hand(c + np.array([0, -1.5 * r]), gl.POSE_POINT)]] * 30, t0=2.0)
    assert out.active and out.jz > 0.9 and out.jy == 0.0


def test_arm_center_is_deadzone():
    out = run(gl.GestureMapper(), [[hand(arm_center() + 5)]] * 20)
    assert out.active and out.jx == 0.0 and out.jy == 0.0


def test_open_hand_releases():
    c, r = arm_center(), R(CFG.arm)
    m = gl.GestureMapper()
    assert run(m, [[hand(c + np.array([0, -1.5 * r]))]] * 30).jy > 0.9
    out = run(m, [[hand(c + np.array([0, -1.5 * r]), gl.POSE_OPEN)]] * 10, t0=2.0)
    assert not out.active and out.jy == 0.0


def test_ambiguous_pose_keeps_control_and_mode():
    c, r = arm_center(), R(CFG.arm)
    p = c + np.array([0, -1.5 * r])
    assert gl.classify_pose(_ambiguous_hand(p).landmarks) == gl.POSE_OTHER
    m = gl.GestureMapper()
    assert run(m, [[hand(p)]] * 30).jy > 0.9
    out = run(m, [[_ambiguous_hand(p)]] * 30, t0=2.0)       # 拳頭轉角度：不能被當成放開、也不換模式
    assert out.active and out.arm_mode == gl.MODE_HORIZONTAL and out.jy > 0.9


def test_hand_lost_zeroes_after_grace():
    c, r = arm_center(), R(CFG.arm)
    m = gl.GestureMapper()
    run(m, [[hand(c + np.array([1.5 * r, 0]))]] * 30)
    t_last = 29 / 30
    assert m.update([], W, H, t_last + 0.1).jx > 0.9          # 短暫掉偵測：保留
    out = m.update([], W, H, t_last + 0.6)                    # 超過寬限：歸零
    assert out.jx == 0.0 and not out.active


def test_reacquired_hand_uses_current_pose_immediately():
    c, r = arm_center(), R(CFG.arm)
    m = gl.GestureMapper()
    run(m, [[hand(c + np.array([0, -1.5 * r]))]] * 10)
    m.update([], W, H, 5.0)                                   # 追丟很久
    out = m.update([hand(c + np.array([0, -1.5 * r]))], W, H, 5.1)   # 重新抓到的第一幀就握著
    assert out.active


def test_anchor_mode_uses_grab_position_as_center():
    cfg = gl.MapperConfig(arm=gl.StickConfig(center=(0.75, 0.55), mode="anchor"))
    m = gl.GestureMapper(cfg)
    p0 = np.array([1000.0, 300.0])
    out = run(m, [[hand(p0)]] * 20)
    assert out.jx == 0.0 and out.jy == 0.0
    out = run(m, [[hand(p0 + np.array([R(cfg.arm) * 1.5, 0]))]] * 40, t0=1.0)
    assert out.jx > 0.9


# ---- 左手：視角 -----------------------------------------------------------
def test_camera_orbit_and_zoom():
    c, r = cam_center(), R(CFG.camera)
    out = run(gl.GestureMapper(), [[hand(c + np.array([1.5 * r, 0]))]] * 40)
    assert out.cam_active and out.cam_orbit == pytest.approx(1.0, abs=1e-3) and out.cam_zoom == pytest.approx(0.0, abs=1e-9)
    assert not out.active and out.jx == out.jy == out.jz == 0.0           # 左手不會動到手臂
    out = run(gl.GestureMapper(), [[hand(c + np.array([0, -1.5 * r]))]] * 40)
    assert out.cam_zoom == pytest.approx(1.0, abs=1e-3)                   # 往上 = 放大
    out = run(gl.GestureMapper(), [[hand(c + np.array([0, 1.5 * r]))]] * 40)
    assert out.cam_zoom == pytest.approx(-1.0, abs=1e-3)


def test_camera_open_hand_does_nothing():
    c, r = cam_center(), R(CFG.camera)
    out = run(gl.GestureMapper(), [[hand(c + np.array([1.5 * r, 0]), gl.POSE_OPEN)]] * 30)
    assert not out.cam_active and out.cam_orbit == 0.0


def test_both_hands_together():
    ra, rc = R(CFG.arm), R(CFG.camera)
    hands = [hand(arm_center() + np.array([2 * ra, 0])), hand(cam_center() + np.array([0, -2 * rc]))]
    out = run(gl.GestureMapper(), [hands] * 40)
    assert out.jx == pytest.approx(1.0, abs=1e-3) and out.cam_zoom == pytest.approx(1.0, abs=1e-3)


# ---- 回原位 ---------------------------------------------------------------
def test_home_needs_raised_open_hands():
    low = [hand(arm_center(), gl.POSE_OPEN), hand(cam_center(), gl.POSE_OPEN)]
    m = gl.GestureMapper()
    assert all(m.update(low, W, H, i / 30).event is None for i in range(90))
    y = 0.15 * H
    raised = [hand((0.75 * W, y), gl.POSE_OPEN), hand((0.25 * W, y), gl.POSE_OPEN)]
    m = gl.GestureMapper()
    events = [m.update(raised, W, H, i / 30).event for i in range(90)]
    assert events.count("home") == 1


def test_both_fists_do_not_trigger_home():
    hands = [hand(arm_center()), hand(cam_center())]
    m = gl.GestureMapper()
    assert all(m.update(hands, W, H, i / 30).event is None for i in range(90))


# ---- 協定 ----------------------------------------------------------------
def test_protocol_roundtrip():
    msg = proto.make_cmd(5, 0.5, -0.25, 1.0, True, False, proto.EVENT_HOME, 3, cam_orbit=-0.5, cam_zoom=0.25)
    back = proto.decode(proto.encode(msg))
    assert back["jx"] == 0.5 and back["event"] == "home" and back["event_id"] == 3
    assert back["cam_orbit"] == -0.5 and back["cam_zoom"] == 0.25
    assert proto.decode(b"\xff\xfe garbage") is None
    assert proto.decode(b"[1, 2]") is None
