"""Offline dashboard checks: camera mapping, actions, and truthful live states."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


MODULE_DIR = Path(__file__).resolve().parents[1] / "python" / "mm_gripper"


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, MODULE_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Other applications have same-name modules. Keep imports private to this test.
_saved = {name: sys.modules.get(name) for name in ("hand_geometry", "gesture_logic", "hud")}
try:
    hg = _load("hand_geometry", "hand_geometry.py")
    gl = _load("gesture_logic", "gesture_logic.py")
    _load("hud", "hud.py")
    dashboard = _load("mm_test_dashboard_hud", "dashboard_hud.py")
finally:
    for _name, _module in _saved.items():
        if _module is None:
            sys.modules.pop(_name, None)
        else:
            sys.modules[_name] = _module


@pytest.fixture
def scene():
    cfg = gl.MapperConfig(home_zone=False, clutch_mode="one_hand")
    mapper = gl.GestureMapper(cfg)
    return dashboard.DashboardHud(cfg), mapper, gl.ControlOutput()


@pytest.mark.parametrize("width,height", [(1280, 720), (640, 480), (480, 640)])
def test_camera_fit_preserves_full_source_and_inverse_mapping(scene, width, height):
    hud, mapper, out = scene
    frame = np.full((height, width, 3), 70, np.uint8)
    frame[:20, :20] = (1, 30, 240)
    frame[-20:, -20:] = (230, 40, 2)
    result = hud.draw(frame, mapper, out, {"isaac_ok": True})
    assert result.shape == (1080, 1920, 3)
    x0, y0, x1, y1 = hud.camera_rect
    assert 0 <= x0 < x1 <= hud.CAMERA_WIDTH
    assert 88 <= y0 < y1 <= hud.VIDEO_BOTTOM                       # 下面是遊戲狀態列
    if width / height == 16 / 9:                                   # 16:9 鏡頭剛好填滿，沒有黑邊
        assert (x0, y0, x1, y1) == (0, 88, hud.CAMERA_WIDTH, hud.VIDEO_BOTTOM)
    assert (x1 - x0) / (y1 - y0) == pytest.approx(width / height, abs=0.003)
    assert hud.camera_point(x0, y0) == (0, 0)
    assert hud.camera_point((x0 + x1) / 2, (y0 + y1) / 2) == pytest.approx((width / 2, height / 2))
    assert np.array_equal(result[y0 + 5, x0 + 5], frame[0, 0])
    assert np.array_equal(result[y1 - 6, x1 - 6], frame[-1, -1])
    for point in ((x0 - 1, y0), (x1, y1 - 1), (100, 44), (1600, 500), (100, 1000)):   # 標題列 / 右欄 / 狀態列
        assert hud.camera_point(*point) is None


def test_redraw_does_not_modify_source_or_accumulate_overlays(scene):
    hud, mapper, out = scene
    frame = np.full((720, 1280, 3), 100, np.uint8)
    before = frame.copy()
    info = {"camera_stale": True, "camera_error": "相機中斷", "paused": True}
    first = hud.draw(frame, mapper, out, info)
    second = hud.draw(frame, mapper, out, info)
    assert np.array_equal(frame, before)
    assert np.array_equal(first, second)


def test_shortcut_clicks_and_pro_panel_actions(scene):
    hud, mapper, out = scene
    frame = np.zeros((480, 640, 3), np.uint8)
    hud.draw(frame, mapper, out, {"isaac_ok": True})
    expected = {( "key", key) for key in ("h", "b", "r", "o", " ", "j", "p", "q")}
    assert {button[-1] for button in hud.buttons} == expected
    for x0, y0, x1, y1, action in hud.buttons:
        assert hud.hit((x0 + x1) // 2, (y0 + y1) // 2) == action
    assert hud.hit(500, 500) is None
    rows = [("rate_speed", "最快速度", "15 cm/s", True, ""),
            ("max_speed", "手臂速度", "—", False, "")]
    hud.draw(frame, mapper, out, {"mode": "pro", "params": rows})
    actions = {button[-1] for button in hud.buttons}
    assert {("param", "rate_speed", -1), ("param", "rate_speed", 1),
            ("reset",), ("key", "p")} <= actions
    assert not any(action[:2] == ("param", "max_speed") for action in actions)
    assert ("key", "q") not in actions  # previous mode's hit regions were removed


def _capture_text(hud):
    labels = []
    original = hud.text.put

    def capture(image, text, *args, **kwargs):
        labels.append(text)
        return original(image, text, *args, **kwargs)

    hud.text.put = capture
    return labels


def test_stale_camera_never_claims_live_tracking_or_following(scene):
    hud, mapper, out = scene
    mapper.right.present = mapper.left.present = True
    out.clutch = True
    labels = _capture_text(hud)
    hud.draw(np.zeros((480, 640, 3), np.uint8), mapper, out,
             {"isaac_ok": True, "camera_stale": True, "fps": 30})
    text = "\n".join(labels)
    assert "手部追蹤已中斷" in text
    assert "已偵測" not in text
    assert "30 FPS" not in text
    assert "手臂跟著右手" not in text
    assert "影像中斷" in text


def test_pause_calibration_tutorial_recording_and_errors_stay_visible(scene):
    hud, mapper, out = scene
    labels = _capture_text(hud)
    original = hud.video_text.put                   # 校正的圓圈 / 回饋畫在鏡頭畫面上

    def capture_video(image, text, *args, **kwargs):
        labels.append(text)
        return original(image, text, *args, **kwargs)

    hud.video_text.put = capture_video
    info = {"isaac_ok": False, "paused": True, "camera_error": "無法讀取相機",
            "rec": 65, "calib": {"progress": (0, "prep", 0.5), "total": 2,
                                   "instruction": "右手張開", "warning": "請伸直手指"},
            "tutorial": {"index": 1, "total": 5, "title": "放入圓圈",
                         "hint": "將右手放進右側圓圈", "done": False}}
    hud.draw(np.zeros((480, 640, 3), np.uint8), mapper, out, info)
    text = "\n".join(labels)
    for expected in ("暫停中", "無法讀取相機", "右手張開", "放入圓圈", "錄影 1:05"):
        assert expected in text
    labels.clear()                                  # 相機正常時：校正的圓圈上有手勢、進度和重來的原因
    calib = dict(info["calib"], waiting=False, pose="open", pose_text="手張開", pose_ok=False,
                 step_progress=0.5, remaining=2.0)
    hud.draw(np.zeros((480, 640, 3), np.uint8), mapper, out, dict(info, camera_error=None, calib=calib))
    text = "\n".join(labels)
    for expected in ("1 / 2　手張開", "手指再張開一點", "請伸直手指", "跳過校正（K）"):
        assert expected in text


def test_live_operation_reflects_clutch_mode_and_connection(scene):
    hud, mapper, out = scene
    mapper.right.present = True
    out.clutch = True
    labels = _capture_text(hud)
    frame = np.zeros((480, 640, 3), np.uint8)
    hud.draw(frame, mapper, out, {"isaac_ok": True, "fps": 29.9})
    assert "手臂跟著右手（搖桿）" in labels
    assert "手部追蹤 30 FPS" in labels
    labels.clear()
    hud.draw(frame, mapper, out, {"isaac_ok": False})
    assert "等待 Isaac Sim" in labels
    assert not any("手臂跟著" in label for label in labels)


def test_flat_text_cache_has_no_dark_outline(scene):
    hud, _, _ = scene
    if not hud.text.cjk:
        pytest.skip("CJK fonts unavailable in this environment")
    first = hud.text._render("目前操作", 24, dashboard.RED, "regular")
    second = hud.text._render("目前操作", 24, dashboard.RED, "regular")
    assert first is second
    opaque = first[:, :, 3] > 0
    assert opaque.any()
    assert np.all(first[:, :, :3][opaque] == dashboard.RED)


def test_pro_retains_gripper_arm_depth_and_connected_minimap(scene):
    hud, mapper, out = scene
    mapper.right.present = True
    mapper.right.pos_cam = np.array([0., 0., 0.65])
    labels = []
    original = hud.video_text.put

    def capture(image, text, *args, **kwargs):
        labels.append(text)
        return original(image, text, *args, **kwargs)

    hud.video_text.put = capture
    frame = np.zeros((720, 1280, 3), np.uint8)
    info = {"mode": "pro", "isaac_ok": True,
            "telem": {"tcp": [0.5, 0., 0.3], "grip_meas": {"A": 0.4},
                      "cam": {"azim": 45, "dist": 1.8}, "game": {"objects": []}}}
    hud.draw(frame, mapper, out, info)
    for expected in ("夾爪", "手臂速度", "手離鏡頭 0.65 m", "俯視", "高度", "視角 45° · 1.8 m"):
        assert expected in labels
    labels.clear()
    hud.draw(frame, mapper, out, dict(info, isaac_ok=False))
    assert "俯視" not in labels
    labels.clear()
    hud.draw(frame, mapper, out, dict(info, mode="play"))
    assert not {"夾爪", "手臂速度", "俯視"}.intersection(labels)


def test_middle_finger_warning_in_center_of_camera(scene):
    hud, mapper, out = scene
    labels = []
    original = hud.text.put

    def capture(image, text, org, *args, **kwargs):
        labels.append((text, org))
        return original(image, text, org, *args, **kwargs)

    hud.text.put = capture
    hud.draw(np.zeros((720, 1280, 3), np.uint8), mapper, out, {"isaac_ok": True})
    assert "請勿對著螢幕比中指" not in [t for t, _ in labels]
    labels.clear()
    hud.draw(np.zeros((720, 1280, 3), np.uint8), mapper, gl.ControlOutput(rude=True), {"isaac_ok": True})
    org = dict(labels)["請勿對著螢幕比中指"]
    x0, y0, x1, y1 = hud.camera_rect
    assert org == ((x0 + x1) // 2, (y0 + y1) // 2)


def test_pro_dance_page_tabs_and_test_buttons(scene):
    hud, mapper, out = scene
    pages = (("params", "參數"), ("dance", "手臂跳舞"))

    def actions(dance, isaac_ok=True):
        info = {"mode": "pro", "isaac_ok": isaac_ok, "page": "dance", "pages": pages, "params": [],
                "dance": dance, "dance_rows": [("dance_style", "一局結束時表演", "輪流", isaac_ok, None)]}
        hud.draw(np.zeros((720, 1280, 3), np.uint8), mapper, out, info)
        return [b[4] for b in hud.buttons]

    idle = {"state": "idle", "move": None, "move_t": 0.0, "move_sec": 8.0, "loop_t": 0.0, "loop_sec": 16.0,
            "moves": (("搖擺拍手", "a"), ("畫 8 字", "b"))}
    got = actions(idle)
    assert ("page", "params") in got and ("page", "dance") not in got   # 目前這一頁不用再按
    assert ("dance", "start") in got and ("dance", "write") in got and ("param", "rate_speed", 1) not in got
    assert ("param", "dance_style", 1) in got                            # 一局結束時表演什麼
    got = actions(dict(idle, state="test", style="dance", move=1, move_t=2.0, loop_t=10.0))
    assert ("dance", "stop") in got and ("dance", "start") not in got
    got = actions(dict(idle, state="test", style="write", text="Miis Lab", letter=3, done=False, progress=0.5))
    assert ("dance", "stop") in got and ("dance", "write") not in got
    got = actions(dict(idle, state="off"), isaac_ok=False)                # 沒連線：不能試
    assert ("dance", "start") not in got and ("dance", "write") not in got and ("dance", "stop") not in got
