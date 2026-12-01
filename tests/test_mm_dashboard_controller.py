"""Controller integration without a camera, model, desktop or Isaac process."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("startup_failure", [False, True])
def test_dashboard_refreshes_without_camera_and_routes_shortcut_clicks(tmp_path, startup_failure):
    # A separate process keeps mm_class/mm_gripper's identically named modules isolated.
    source = Path(__file__).resolve().parents[1] / "python" / "mm_gripper"
    program = r'''
import os, sys, types
from unittest.mock import patch
import cv2
import gesture_controller as controller
from tuning import Tuning

startup_failure = os.environ["MM_TEST_CAMERA_START_FAILURE"] == "1"
cleanup = {"camera": False, "tracker": False}

class Camera:
    last_error = "相機未連線"
    def __init__(self, *args, **kwargs): pass
    def start(self):
        if startup_failure:
            raise RuntimeError("沒有找到 USB 網路攝影機\n詳細排查方式")
        return self
    def read(self): return -1, None
    def stop(self): cleanup["camera"] = True

class Tracker:
    has_z = True
    name = "test"
    def close(self): cleanup["tracker"] = True
    def process(self, frame): raise AssertionError("No camera frame should reach inference")

sys.modules["hand_tracker"] = types.SimpleNamespace(create_tracker=lambda *a, **kw: Tracker())
import camera_source
camera_source.CameraSource = Camera
from dashboard_hud import DashboardHud
original_draw = DashboardHud.draw
frames, states, pending, commands = [], [], [], []
callback = None

def draw(self, frame, mapper, out, info):
    result = original_draw(self, frame, mapper, out, info)
    states.append(dict(info))
    frames.append(result.shape)
    actions = [("calib", "skip"), ("tutorial", "skip"), ("game", "start"), ("key", " "), ("key", "p")]
    if len(states) <= len(actions):
        wanted = actions[len(states) - 1]
        rect = next(b for b in self.buttons if b[4] == wanted)
        pending.append(((rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2))
    return result

def set_callback(name, fn):
    global callback
    callback = fn

def show(name, frame):
    if pending:
        x, y = pending.pop(0)
        callback(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)

def wait(delay):
    return ord("q") if states and states[-1]["mode"] == "pro" else -1

def send(link, out, paused, params=None):
    commands.append((paused, link._event))

clock = [0.0]
def now():
    clock[0] += 0.1
    return clock[0]

sys.argv = ["gesture_controller.py", "--source", "usb", "--ui", "dashboard", "--mode", "play"]
with patch.object(controller, "Tuning", lambda: Tuning(path="")), \
     patch.object(controller.IsaacLink, "send", send), \
     patch.object(controller.time, "monotonic", now), \
     patch.object(DashboardHud, "draw", draw), \
     patch.object(cv2, "namedWindow"), patch.object(cv2, "resizeWindow"), \
     patch.object(cv2, "setWindowTitle"), patch.object(cv2, "destroyAllWindows"), \
     patch.object(cv2, "setMouseCallback", set_callback), patch.object(cv2, "imshow", show), \
     patch.object(cv2, "waitKey", wait), patch.object(cv2, "getWindowProperty", return_value=1):
    controller.main()
assert len(states) >= 6, states
assert all(shape == (1080, 1920, 3) for shape in frames), frames
assert states[0]["camera_stale"] and not states[0]["isaac_ok"], states[0]
stages = list(dict.fromkeys(state["stage"] for state in states))
assert stages == ["calib", "tutorial", "ready", "play"], states
assert any(state["stage"] == "play" and state["paused"] for state in states), states
assert states[-1]["mode"] == "pro", states
assert commands[0] == (True, None) and (False, controller.proto.EVENT_RESET_GAME) in commands, commands
assert cleanup == {"camera": True, "tracker": True}, cleanup
if startup_failure:
    assert "沒有找到 USB 網路攝影機" in states[0]["camera_error"], states[0]
    assert "重新啟動" in states[0]["camera_error"], states[0]
    assert "詳細排查方式" not in states[0]["camera_error"], states[0]
print("dashboard camera outage + shortcut integration passed")
'''
    result = subprocess.run([sys.executable, "-c", program], cwd=tmp_path,
                            env={**os.environ, "PYTHONPATH": str(source),
                                 "MM_TEST_CAMERA_START_FAILURE": "1" if startup_failure else "0"},
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
