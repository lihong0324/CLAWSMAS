"""兩個手勢程式同時開著時，Isaac 只聽最新開的那個（「準備好了」閃爍、沒校正就開始的原因）"""
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "mm_gripper"))

import game_rules as rules  # noqa: E402


def test_newest_program_takes_over_and_old_one_is_ignored():
    owner = {}
    assert rules.accept_sender(owner, 1, 0.0) == (True, True)       # 第一個程式
    assert rules.accept_sender(owner, 1, 0.03) == (True, False)
    assert rules.accept_sender(owner, 2, 0.05) == (True, True)      # 新開的接手
    for k in range(50):                                             # 兩個輪流送：只聽新的
        t = 0.06 + k * 0.03
        assert rules.accept_sender(owner, 1, t) == (False, False)
        assert rules.accept_sender(owner, 2, t + 0.01) == (True, False)
    assert owner["sid"] == 2


def test_old_program_resumes_after_new_one_closes():
    owner = {}
    rules.accept_sender(owner, 1, 0.0)
    rules.accept_sender(owner, 2, 0.1)
    assert rules.accept_sender(owner, 1, 0.5)[0] is False
    assert rules.accept_sender(owner, 1, 0.1 + rules.OWNER_TIMEOUT_SEC + 0.1) == (True, True)   # 新的關掉了
    assert rules.accept_sender(owner, 2, 1.3) == (False, False)     # 剛關掉的那個不能搶回來（它已經是舊的）


def test_restarted_program_always_takes_over():
    owner = {}
    for sid in range(1, 40):
        assert rules.accept_sender(owner, sid, sid * 0.01) == (True, True)
    assert len(owner["retired"]) <= 32


def test_gesture_link_reports_busy_when_isaac_ignores_it():
    """Isaac 回 {"type": "busy"} = 被忽略：手勢端顯示「另一個手勢程式正在控制 Isaac」"""
    source = Path(__file__).resolve().parents[1] / "python" / "mm_gripper"
    program = r'''
import socket, time
import gesture_controller as controller
link = controller.IsaacLink("127.0.0.1", 9)
link.sock.bind(("127.0.0.1", 0))
assert not link.busy
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.sendto(b'{"type":"busy"}', link.sock.getsockname())
for _ in range(100):
    link.poll()
    if link.busy:
        break
    time.sleep(0.01)
assert link.busy and not link.connected
'''
    result = subprocess.run([sys.executable, "-c", program], env={**os.environ, "PYTHONPATH": str(source)},
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
