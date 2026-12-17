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
cleanup = {"camera": False, "tracker": False, "retry": False}

class Camera:
    last_error = "相機未連線"
    def __init__(self, *args, **kwargs): pass
    def start(self):
        if startup_failure:
            raise RuntimeError("沒有找到 USB 網路攝影機\n詳細排查方式")
        return self
    def start_retry(self): cleanup["retry"] = True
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

def send(link, out, paused, params=None, tutorial=None, stage=None):
    commands.append((paused, link._event))

clock = [0.0]
def now():
    clock[0] += 0.1
    return clock[0]

sys.argv = ["gesture_controller.py", "--source", "usb", "--ui", "dashboard", "--mode", "play", "--no-sound"]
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
# 啟動 = 物體歸位、練習（不計時）；按開始 = 開始計時的一局
assert commands[0] == (True, controller.proto.EVENT_RESET_GAME), commands
assert (False, controller.proto.EVENT_START_GAME) in commands, commands
assert cleanup == {"camera": True, "tracker": True, "retry": startup_failure}, cleanup
if startup_failure:                                 # 開不起來：背景一直重試，接上相機就恢復（不用重開程式）
    assert "沒有找到 USB 網路攝影機" in states[0]["camera_error"], states[0]
    assert "自動連線" in states[0]["camera_error"], states[0]
    assert "詳細排查方式" not in states[0]["camera_error"], states[0]
print("dashboard camera outage + shortcut integration passed")
'''
    result = subprocess.run([sys.executable, "-c", program], cwd=tmp_path,
                            env={**os.environ, "PYTHONPATH": str(source),
                                 "MM_TEST_CAMERA_START_FAILURE": "1" if startup_failure else "0"},
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr


def test_switch_between_gestures_and_gamepad_mid_game(tmp_path):
    """J / 手把 CREATE：用相機玩到一半換成手把、再換回手勢（假相機、假手把，不需要 pygame / Isaac）"""
    source = Path(__file__).resolve().parents[1] / "python" / "mm_gripper"
    program = r'''
import sys, types
from unittest.mock import patch
import numpy as np
import cv2
import gesture_controller as controller
import gamepad
from tuning import Tuning

loops = [0]
tracked = []                                   # 每一次手部辨識是第幾圈

class Camera:
    last_error = None
    def __init__(self, *args, **kwargs): self.fid = 0
    def start(self): return self
    def read(self):
        self.fid += 1
        return self.fid, np.zeros((720, 1280, 3), np.uint8)
    def stop(self): pass

class Tracker:
    has_z = True
    name = "test"
    def process(self, frame):
        tracked.append(loops[0])
        return []
    def close(self): pass

class Pad:
    def rumble(self, cue): return False
    name = "Fake Pad"
    def __init__(self): pass
    def read(self):
        n = loops[0]
        if 20 <= n < 22: return gamepad.PadState(buttons=frozenset({"options"}))   # 開始一局
        if 30 <= n < 40: return gamepad.PadState(rx=1.0)                           # 手臂往右
        if 50 <= n < 52: return gamepad.PadState(buttons=frozenset({"create"}))    # 換回手勢
        return gamepad.PadState()
    def close(self): pass

sys.modules["hand_tracker"] = types.SimpleNamespace(create_tracker=lambda *a, **kw: Tracker())
import camera_source
camera_source.CameraSource = Camera
gamepad.PadReader = Pad
sent, infos = [], []

def wait(delay):
    loops[0] += 1
    n = loops[0]
    return {10: ord("j"), 70: ord("q")}.get(n, -1)

def send(link, out, paused, params=None, tutorial=None, stage=None):
    sent.append((loops[0], stage, paused, out.clutch, out.clutch_id, np.array(out.arm_vel)))

original_draw = controller.__dict__.get("Hud")
from hud import Hud
real_draw = Hud.draw
def draw(self, frame, mapper, out, info):
    infos.append((loops[0], info["backend"], info["stage"], self.hide_home_zones))
    return real_draw(self, frame, mapper, out, info)

sys.argv = ["gesture_controller.py", "--source", "usb", "--mode", "play", "--no-sound"]
with patch.object(controller, "Tuning", lambda: Tuning(path="")), \
     patch.object(controller.IsaacLink, "send", send), \
     patch.object(Hud, "draw", draw), \
     patch.object(controller.time, "sleep"), \
     patch.object(cv2, "namedWindow"), patch.object(cv2, "resizeWindow"), \
     patch.object(cv2, "setWindowTitle"), patch.object(cv2, "destroyAllWindows"), \
     patch.object(cv2, "setMouseCallback"), patch.object(cv2, "imshow"), patch.object(cv2, "moveWindow"), \
     patch.object(cv2, "waitKey", wait), patch.object(cv2, "getWindowProperty", return_value=1):
    controller.main()

def at(n):
    return [s for s in sent if s[0] == n][-1]

assert at(5)[1] == "calib" and tracked and tracked[0] <= 5, sent[:5]          # 一開始：手勢、校正
assert not [n for n in tracked if 11 <= n < 50], tracked                       # 手把期間不跑手部辨識
assert at(15)[1] == "ready", at(15)                                            # 換手把：跳過校正 / 教學
assert at(25)[1] == "play" and not at(25)[2], at(25)                           # OPTIONS = 開始一局
s = at(35)
assert s[3] and s[5][0] > 0.1, s                                               # 右搖桿：手臂往右
assert [i for i in infos if 12 <= i[0] < 50 and (i[1] != "PS5 手把" or not i[3])] == [], infos
pad_id = s[4]
back = at(65)
assert not back[3] and back[1] == "play", back                                 # 換回手勢：還沒放手進圓圈 -> 不動
assert [n for n in tracked if n > 52], tracked                                 # 手部辨識恢復
assert infos[-1][1].startswith("test") and not infos[-1][3], infos[-1]
print("switch ok, pad clutch id", pad_id)
'''
    result = subprocess.run([sys.executable, "-c", program], cwd=tmp_path,
                            env={**os.environ, "PYTHONPATH": str(source)},
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_space_before_calibration_never_starts_a_round(tmp_path):
    """還沒校正 / 教學前：鍵盤空白鍵、手把 OPTIONS、Isaac 視窗的空白鍵都不會開始一局"""
    source = Path(__file__).resolve().parents[1] / "python" / "mm_gripper"
    program = r'''
import sys, time, types
from unittest.mock import patch
import numpy as np
import cv2
import gesture_controller as controller
import gamepad
from tuning import Tuning

loops = [0]

class Camera:
    last_error = None
    def __init__(self, *args, **kwargs): self.fid = 0
    def start(self): return self
    def read(self):
        self.fid += 1
        return self.fid, np.zeros((720, 1280, 3), np.uint8)
    def stop(self): pass

class Tracker:
    has_z = True
    name = "test"
    def process(self, frame): return []
    def close(self): pass

class Pad:
    def rumble(self, cue): return False
    name = "Fake Pad"
    def __init__(self): pass
    def read(self):
        if 20 <= loops[0] < 22: return gamepad.PadState(buttons=frozenset({"options"}))   # 手勢模式按 OPTIONS
        return gamepad.PadState()
    def close(self): pass

sys.modules["hand_tracker"] = types.SimpleNamespace(create_tracker=lambda *a, **kw: Tracker())
import camera_source
camera_source.CameraSource = Camera
gamepad.PadReader = Pad
sent, fired = [], []

def wait(delay):
    loops[0] += 1
    return {10: ord(" "), 60: ord("q")}.get(loops[0], -1)

def send(link, out, paused, params=None, tutorial=None, stage=None):
    sent.append((loops[0], stage))

def fire(link, event):
    fired.append((loops[0], event))

def poll(link):                                   # 假的 Isaac：第 30 圈在 Isaac 視窗按了空白鍵
    link.telem = {"type": "telem", "space": 1 if loops[0] >= 30 else 0, "game": {"state": "off"}}
    link.telem_t = time.monotonic()

sys.argv = ["gesture_controller.py", "--source", "usb", "--mode", "play", "--no-sound"]
with patch.object(controller, "Tuning", lambda: Tuning(path="")), \
     patch.object(controller.IsaacLink, "send", send), \
     patch.object(controller.IsaacLink, "fire", fire), \
     patch.object(controller.IsaacLink, "poll", poll), \
     patch.object(controller.time, "sleep"), \
     patch.object(cv2, "namedWindow"), patch.object(cv2, "resizeWindow"), \
     patch.object(cv2, "setWindowTitle"), patch.object(cv2, "destroyAllWindows"), \
     patch.object(cv2, "setMouseCallback"), patch.object(cv2, "imshow"), patch.object(cv2, "moveWindow"), \
     patch.object(cv2, "waitKey", wait), patch.object(cv2, "getWindowProperty", return_value=1):
    controller.main()

assert {s for n, s in sent if n < 60} == {"calib"}, sent       # 60 = 按 q 離開（送放開）
assert controller.proto.EVENT_START_GAME not in [e for _, e in fired], fired
print("space ignored before calibration")
'''
    result = subprocess.run([sys.executable, "-c", program], cwd=tmp_path,
                            env={**os.environ, "PYTHONPATH": str(source)},
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_random_keys_and_pad_soak_keeps_the_game_flow(tmp_path):
    """穩定性：亂按鍵盤 + 亂按手把（含中途切換手勢 / 手把）跑幾千圈，不會當掉，
    而且一局只能從「準備好了」開始（不會跳過校正 / 教學），遊戲結束一定到結果畫面"""
    source = Path(__file__).resolve().parents[1] / "python" / "mm_gripper"
    program = r'''
import random, sys, time, types
from unittest.mock import patch
import numpy as np
import cv2
import gesture_controller as controller
import gamepad
from tuning import Tuning

rng = random.Random(7)
LOOPS = 4000
loops = [0]
stages = []                                     # 每一圈的 stage（send 收到的）
fired = []

class Camera:
    last_error = None
    def __init__(self, *args, **kwargs): self.fid = 0
    def start(self): return self
    def read(self):
        if rng.random() < 0.9:                  # 偶爾沒有新畫面
            self.fid += 1
        return self.fid, np.zeros((480, 640, 3), np.uint8)
    def stop(self): pass

class Tracker:
    has_z = True
    name = "test"
    def process(self, frame): return []
    def close(self): pass

BUTTONS = ["cross", "circle", "options", "create", "triangle", "square"]
class Pad:
    def rumble(self, cue): return False
    def __init__(self): self.name = "Fake Pad"
    def read(self):
        r = rng.random()
        if r < 0.03:
            self.name = "" if self.name else "Fake Pad"      # 拔掉 / 接上
        if not self.name:
            return None
        if r < 0.25:
            return gamepad.PadState(lx=rng.uniform(-1, 1), ly=rng.uniform(-1, 1), rx=rng.uniform(-1, 1),
                                    ry=rng.uniform(-1, 1), l2=rng.random(), r2=rng.random(),
                                    buttons=frozenset(rng.sample(BUTTONS, rng.randint(0, 2))))
        return gamepad.PadState()
    def close(self): pass

sys.modules["hand_tracker"] = types.SimpleNamespace(create_tracker=lambda *a, **kw: Tracker())
import camera_source
camera_source.CameraSource = Camera
gamepad.PadReader = Pad

KEYS = " " * 6 + "tkbhrocgj-=p"
def wait(delay):
    loops[0] += 1
    if loops[0] >= LOOPS:
        return ord("q")
    return ord(rng.choice(KEYS)) if rng.random() < 0.08 else -1

def send(link, out, paused, params=None, tutorial=None, stage=None):
    stages.append(stage)
    assert np.all(np.isfinite(out.hand)) and (out.arm_vel is None or np.all(np.isfinite(out.arm_vel)))

game = {"state": "off", "until": 0, "space": 0}
def fire(link, event):
    fired.append((loops[0], stages[-1] if stages else None, event))
    if event == controller.proto.EVENT_START_GAME:
        game["state"], game["until"] = "playing", loops[0] + rng.randint(5, 200)
    elif event == controller.proto.EVENT_RESET_GAME:
        game["state"] = "practice"

def poll(link):                                 # 假的 Isaac：一局跑一陣子就結束；偶爾在 Isaac 視窗按空白鍵、偶爾斷線
    if game["state"] == "playing" and loops[0] >= game["until"]:
        game["state"] = "finished"
    if rng.random() < 0.01:
        game["space"] += 1
    if rng.random() < 0.97:
        link.telem = {"type": "telem", "space": game["space"],
                      "game": {"state": game["state"], "score": 1, "total": 3,
                               "result": {"reason": "time", "score": 1, "total": 3, "time_used": 120.0}}}
        link.telem_t = time.monotonic()

sys.argv = ["gesture_controller.py", "--source", "usb", "--mode", "play", "--no-sound"]
with patch.object(controller, "Tuning", lambda: Tuning(path="")), \
     patch.object(controller.Calibration, "save", lambda self: None), \
     patch.object(controller.IsaacLink, "send", send), \
     patch.object(controller.IsaacLink, "fire", fire), \
     patch.object(controller.IsaacLink, "poll", poll), \
     patch.object(controller.time, "sleep"), \
     patch.object(cv2, "namedWindow"), patch.object(cv2, "resizeWindow"), \
     patch.object(cv2, "setWindowTitle"), patch.object(cv2, "destroyAllWindows"), \
     patch.object(cv2, "setMouseCallback"), patch.object(cv2, "imshow"), patch.object(cv2, "moveWindow"), \
     patch.object(cv2, "waitKey", wait), patch.object(cv2, "getWindowProperty", return_value=1):
    controller.main()

seq = [s for s in stages if s is not None]
bad = [(a, b) for a, b in zip(seq, seq[1:]) if b == "play" and a not in ("ready", "play")]
assert not bad, bad                                                    # 一局只能從「準備好了」開始
starts = [f for f in fired if f[2] == controller.proto.EVENT_START_GAME]
assert all(f[1] in ("ready", "play") for f in starts), starts
counts = {s: seq.count(s) for s in set(seq)}
assert {"calib", "tutorial", "ready", "play", "result"} <= set(counts), counts   # 整個流程都有跑到
print("soak ok", loops[0], counts, "starts", len(starts))
'''
    result = subprocess.run([sys.executable, "-c", program], cwd=tmp_path,
                            env={**os.environ, "PYTHONPATH": str(source)},
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    print(result.stdout.splitlines()[-1])
