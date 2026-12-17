# 離線測試 PS5 手把模式的對應（python/mm_gripper/gamepad.py）：不需要手把、pygame、Isaac Sim
#   python -m pytest tests/test_mm_gamepad.py -q
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MY_DIR = os.path.join(ROOT, "python", "mm_gripper")
if MY_DIR not in sys.path:
    sys.path.append(MY_DIR)


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(MY_DIR, filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# mm_class 也有 gesture_logic：gamepad.py 的 `from gesture_logic import` 要拿到 mm_gripper 的版本
_load("hand_geometry", "hand_geometry.py")
gl = _load("mm_gripper_gesture_logic", "gesture_logic.py")
_saved = sys.modules.get("gesture_logic")
sys.modules["gesture_logic"] = gl
gp = _load("mm_gripper_gamepad", "gamepad.py")
if _saved is not None:
    sys.modules["gesture_logic"] = _saved
else:
    del sys.modules["gesture_logic"]
proto = _load("mm_gripper_protocol_for_pad", "mm_protocol.py")


def state(**kw):
    kw["buttons"] = frozenset(kw.get("buttons", ()))
    return gp.PadState(**kw)


def test_no_controller_releases_the_arm():
    out, keys = gp.PadControl().update(None, 0.02)
    assert not out.clutch and keys == []


def test_sticks_at_rest_hold_the_arm_still():
    out, _ = gp.PadControl().update(state(lx=0.05, ly=-0.08, rx=0.1, ry=-0.1, l2=0.03, r2=0.05), 0.02)
    assert out.clutch and out.arm_rate
    assert np.allclose(out.arm_vel, 0.0)
    assert out.cam_orbit == 0.0 and out.cam_zoom == 0.0


def test_right_stick_and_triggers_move_the_arm():
    pad = gp.PadControl(rate_speed=0.2)
    out, _ = pad.update(state(rx=1.0), 0.1)
    assert np.allclose(out.arm_vel, [0.2, 0.0, 0.0])                  # 右
    out, _ = pad.update(state(ry=-1.0), 0.1)
    assert np.allclose(out.arm_vel, [0.0, 0.0, 0.2])                  # 搖桿往上推 = 前
    out, _ = pad.update(state(r2=1.0), 0.1)
    assert np.allclose(out.arm_vel, [0.0, 0.2, 0.0])                  # R2 = 上
    out, _ = pad.update(state(l2=1.0), 0.1)
    assert np.allclose(out.arm_vel, [0.0, -0.2, 0.0])                 # L2 = 下
    half, _ = pad.update(state(rx=0.5), 0.1)
    assert 0.0 < half.arm_vel[0] < 0.1                                # 輕推走得比一半還慢（比較好對準）


def test_hand_is_the_integral_of_velocity_with_a_fixed_clutch_id():
    pad = gp.PadControl(rate_speed=0.2)
    a, _ = pad.update(state(rx=1.0), 0.5)
    b, _ = pad.update(state(rx=1.0), 0.5)
    assert a.clutch_id == b.clutch_id                                  # 同一次「握住」：Isaac 不會重新定錨
    assert np.allclose(b.hand, [0.2, 0.0, 0.0])


def test_cross_closes_and_circle_opens_the_gripper():
    pad = gp.PadControl()
    out, _ = pad.update(state(), 0.02)
    assert out.grasp == 0.0 and all(np.allclose(out.grip[j], 0.0) for j in gl.JAWS)
    out, _ = pad.update(state(buttons={"cross"}), 0.02)
    assert out.grasp == 1.0 and all(out.grip[j][0] == 1.0 for j in gl.JAWS)
    out, _ = pad.update(state(), 0.02)                                 # 放開 ✕ 還是夾著
    assert out.grasp == 1.0
    out, _ = pad.update(state(buttons={"circle"}), 0.02)
    assert out.grasp == 0.0
    pad.update(state(buttons={"cross"}), 0.02)
    pad.open_gripper()                                                 # 鍵盤 O 也能張開
    out, _ = pad.update(state(), 0.02)
    assert out.grasp == 0.0


def test_left_stick_turns_and_zooms_the_view():
    pad = gp.PadControl()
    out, _ = pad.update(state(lx=1.0), 0.02)
    assert out.cam_orbit == 1.0 and out.cam_zoom == 0.0
    out, _ = pad.update(state(ly=-1.0), 0.02)
    assert out.cam_zoom == 1.0                                         # 往上推 = 放大


def test_buttons_send_keys_once_per_press():
    pad = gp.PadControl()
    _, keys = pad.update(state(buttons={"options"}), 0.02)
    assert keys == [" "]
    _, keys = pad.update(state(buttons={"options"}), 0.02)            # 按著不放：不重複
    assert keys == []
    _, keys = pad.update(state(buttons={"triangle", "square"}), 0.02)
    assert sorted(keys) == ["c", "h"]


def test_pad_output_encodes_like_gesture_rate_mode():
    out, _ = gp.PadControl(rate_speed=0.2).update(state(rx=1.0, buttons={"cross"}), 0.1)
    msg = proto.make_cmd(1, 1, out.clutch, out.clutch_id, out.hand, out.grip, out.cam_orbit, out.cam_zoom,
                         grasp=out.grasp, vel=out.arm_vel if out.arm_rate else None)
    assert msg["clutch"] and msg["vel"] == [0.2, 0.0, 0.0] and msg["grasp"] == 1.0
    assert msg["grip"]["A"] == [1.0, 0.5]


def test_switching_to_the_pad_keeps_a_held_gift_and_re_anchors():
    pad = gp.PadControl()
    pad.update(state(rx=1.0), 0.5)
    pad.begin(other_clutch_id=7, grasp=0.8)                           # 手勢握著東西時換成手把
    out, _ = pad.update(state(), 0.02)
    assert out.clutch_id == 8 and out.grasp == 1.0                     # 新的 id（Isaac 重新定錨）、夾爪維持夾著
    assert np.allclose(out.hand, 0.0)
    pad.begin(other_clutch_id=2, grasp=0.1)                           # 手張開時換過來：夾爪張開
    out, _ = pad.update(state(), 0.02)
    assert out.clutch_id == 9 and out.grasp == 0.0


def test_create_button_is_the_switch_key():
    _, keys = gp.PadControl().update(state(buttons={"create"}), 0.02)
    assert keys == [gp.TOGGLE_KEY] == ["j"]


def test_ps_button_opens_the_survey():
    _, keys = gp.PadControl().update(state(buttons={"ps"}), 0.02)
    assert keys == ["s"]


def test_rumble_only_on_grab_and_only_with_a_pad():
    calls = []

    class FakePad:
        def rumble(self, low, high, ms):
            calls.append((low, high, ms))
            return True

    reader = gp.PadReader.__new__(gp.PadReader)          # 不開 pygame
    reader.pad = None
    assert reader.rumble("grab") is False                # 沒接手把
    reader.pad = FakePad()
    assert reader.rumble("tick") is False and calls == []
    assert reader.rumble("score") is True and calls == [gp.RUMBLE["score"]]
    calls.clear()
    assert reader.rumble("grab") is True and calls == [gp.RUMBLE["grab"]]
