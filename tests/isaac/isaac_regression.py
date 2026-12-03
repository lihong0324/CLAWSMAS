# ============================================================
# Isaac Sim headless 回歸測試（mm_gripper）：不經過相機，直接送 UDP 指令，檢查整個遊戲流程
#
#   ./tests/isaac/run_isaac_regression.sh            # 用這個跑（會清掉 conda 環境變數、跑完收掉 Isaac）
#
# 改了夾爪 / 物理 / 夾取輔助 / 籃子 / 物體之後跑一次（約 4 分鐘）。檢查項目：
#   1. 夾取 + 籃子：三種物體各一次（手只握一半、夾爪偏 3 cm、握完馬上抬）-> 搬過籃子牆 -> 放開 -> 得分
#   2. 夾著停在籃子正上方不算分；放進籃子的物體留在籃子裡（不重置），夾出來就扣回來
#   3. 物體外框：外框 group 註冊成功；夾爪對準時綠框、夾住時琥珀色框、放開後沒有外框；物體本身的顏色不變
#   4. 靠近減速：夾爪往物體頂面壓下去時，手臂跟手的比例會降下來；往上離開時全速
#   5. 物理模擬沒有出現 NaN
#   6. 一局：開始時物體歸位、分數歸零、開始計時；時間到結束、結果凍結
#   7. Isaac 視窗按空白鍵（Kit 的播放 / 暫停快捷鍵）暫停了模擬：馬上自動繼續，遙測 space 加一（手勢端當成按了空白鍵）
#   8. 聖誕小鎮的小火車跟著模擬時間繞圈
#   9. 放進籃子輔助：在籃子牆外一點、比牆高的地方放手，物體被導進籃子得分
#  10. 搖桿模式（指令帶 vel）：封包隔幾步才來一個，手臂每一步都在動、速度平順
#  11. 籃子正上方不管多高都算：3 個疊起來全部得分；掉到籃子後方的地上不算分、會被放回桌上
#  12. 夾取範圍：夾爪偏 9 cm 也夾得起來
#  13. 手臂推到最左邊 / 最左後角（到不了就停在最遠的地方）放手，都要算分（籃子在桌子左後角）
#  14. 手臂推到最前面 / 最後面之後還能左右移動（沿著可達範圍的邊界滑動）
# 結果印在最後的 [RESULT]，全部通過時結束碼 = 0。
# 不是 pytest 收集的測試（需要 Isaac Sim 的 python.sh），pytest 只跑 tests/test_*.py。
# ============================================================

import json
import os
import socket
import sys
import time

from isaacsim import SimulationApp

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 50690
simulation_app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.usd  # noqa: E402
from pxr import UsdGeom  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MM = os.path.join(ROOT, "python", "mm_gripper")
app = omni.kit.app.get_app()
ctx = omni.usd.get_context()
ctx.open_stage(os.path.join(ROOT, "mm_demo.usd"))
for _ in range(60):
    app.update()
g = {"__name__": "__main__"}
for name in ("mm_gripper_setup.py", "mm_gripper_isaac_control.py"):
    path = os.path.join(MM, name)
    src = open(path, encoding="utf-8").read()
    if name.endswith("control.py"):
        src = src.replace("MY_CMD_PORT = 50566", f"MY_CMD_PORT = {PORT}")
    g["__file__"] = path                                    # 跟 launch_mm_gripper.py 一樣
    exec(compile(src, path, "exec"), g)
    for _ in range(5):
        app.update()

my, objs, view = g["my"], g["MY_OBJECTS"], g["my_objects_view"]
GOAL, TZ = g["MY_GOAL"], g["_TABLE_Z"]
# 下面的 TCP 目標高度都是 TCP 在三爪指墊（MY_TCP_OFFSET_FROM_HAND = 0.1514）的值：比 Franka 原廠 TCP 低 48 mm，
# 手臂姿態跟搬 TCP 之前（0.40 / 0.38 / 頂面 - 0.035 ...）一樣
stage = ctx.get_stage()
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
seq = [0]
hand = np.zeros(3)
CURL = {f: 0.0 for f in "ABC"}          # 手指實際彎曲度；送出去的夾爪指令套曲線 2.0（跟使用者的設定一樣嚴）
EXPO = 2.0
results = {}


def check(name, ok, detail=""):
    results[name] = bool(ok)
    print(f"[CHECK] {'PASS' if ok else 'FAIL'} {name} {detail}")


def send(clutch=True, event=None, vel=None):
    seq[0] += 1
    msg = {"type": "cmd", "seq": seq[0], "t": time.time(), "sid": 11, "clutch": clutch, "clutch_id": 1,
           "hand": [float(v) for v in hand],
           "grip": {f: [CURL[f] ** EXPO, (CURL[f] * 0.8) ** EXPO] for f in "ABC"},
           "grasp": (CURL["A"] + CURL["B"]) / 2,
           "cam_orbit": 0.0, "cam_zoom": 0.0, "paused": False, "event": event, "event_id": seq[0] if event else 0}
    if vel is not None:
        msg["vel"] = [float(v) for v in vel]
    sock.sendto(json.dumps(msg).encode(), ("127.0.0.1", PORT))


def step(n=1, clutch=True):
    for _ in range(n):
        send(clutch)
        app.update()


def tcp():
    return g["_my_read_tcp"]()[0]


def pose(i):
    p, _ = view.get_world_poses(indices=np.array([i]))
    return np.asarray(p, float).reshape(3)


def move_to(target, timeout=900):
    """手一直往目標推（像真的手一樣持續修正），直到末端到位。靠近物體時手臂會減速，所以要閉迴路"""
    global hand
    target = np.asarray(target, dtype=float)
    for k in range(timeout):
        if k % 6 == 0:
            d = target - my["target_pos"] - my["pending"]
            hand = hand + np.array([d[1], d[2], -d[0]])     # (右 = +y, 上 = +z, 前 = -x)
        step()
        if np.linalg.norm(tcp() - target) < 0.006:
            return True
    return False


def set_curl(v, n=12):
    v = v if isinstance(v, dict) else {f: v for f in "ABC"}
    c0 = dict(CURL)
    for k in range(n):
        for f in "ABC":
            CURL[f] = c0[f] + (v[f] - c0[f]) * (k + 1) / n
        step()


def color(i):
    """合成後的 displayColor = 畫面上物體的顏色"""
    return np.array(UsdGeom.Gprim(stage.GetPrimAtPath(objs[i]["path"])).GetDisplayColorAttr().Get()[0], dtype=float)


def outline(i):
    """Isaac 端記錄的外框狀態（Kit 沒有讀回 selection group 的函式）"""
    return g["_my_outline_state"].get(i, "idle")


def grab(i, off=(0.0, 0.0), curl=(0.5, 0.5, 0.3)):
    """回到原位放好物體 -> 偏 off 套下去 -> 握 curl（0.2 秒）-> 馬上抬起。回傳 (對準時的外框, 夾住後的外框, 夾住後的顏色)"""
    set_curl(0.0, 5)
    step(20)
    xy = np.array(objs[i]["xy"])
    move_to((xy[0], xy[1], 0.352))
    g["_my_place_object"](i, xy)
    step(30)
    p = pose(i)
    move_to((p[0] + off[0], p[1] + off[1], p[2] + objs[i]["size"][2] / 2 - 0.083))
    step(10)
    o_ready = outline(i)
    set_curl(dict(zip("ABC", curl)))
    step(10)
    o_held, c_held = outline(i), color(i)
    move_to((p[0] + off[0], p[1] + off[1], 0.332))
    return o_ready, o_held, c_held


step(120, clutch=False)
step(10)

# 1. 夾取 + 籃子（3. 外框一起看）
gids = g["_my_outline_gid"]
check("outline_groups_registered", gids.get("ready", 0) > 0 and gids.get("held", 0) > 0 and gids["ready"] != gids["held"],
      f"{gids}")
c = GOAL["center"]
# 放進籃子的物體會留在籃子裡：三個分開放。籃子在桌子的 -x / -y 角落，靠桌邊那兩側不要放（掉出去會滾下桌子）；
# 長條的長邊沿 y，放在 -x 那一半的中間
SPOTS = [np.array([0.05, -0.05]), np.array([0.05, 0.05]), np.array([-0.05, 0.0])]
for i, o in enumerate(objs):
    base = np.array(o["color"])
    score0 = my["game"]["score"]
    o_ready, o_held, c_held = grab(i, off=(0.03, 0.0))
    held = my["attached"] is not None
    d = c + SPOTS[i]
    move_to((d[0], d[1], 0.332))
    move_to((d[0], d[1], TZ + GOAL["height"] + o["size"][2] + 0.002))
    set_curl(0.0, 15)
    for _ in range(150):
        step()
    move_to((d[0], d[1], 0.352))
    step(20)
    check(f"basket_{o['name']}", held and my["game"]["score"] > score0, f"夾住 {held} 分數 {score0}->{my['game']['score']}")
    if i == 0:
        check("outline_ready_then_held", o_ready == "ready" and o_held == "held", f"對準 {o_ready} / 夾住 {o_held}")
        check("outline_cleared_after_release", outline(i) == "idle", f"放開後 {outline(i)}")
        check("object_color_unchanged", np.allclose(c_held, base, atol=1e-3) and np.allclose(color(i), base, atol=1e-3),
              f"{np.round(base, 2)} / 夾住時 {np.round(c_held, 2)}")

step(60)
check("objects_stay_in_basket", my["game"]["score"] == len(objs) and len(my["game"]["scored"]) == len(objs),
      f"分數 {my['game']['score']}（練習模式，不會結束）狀態 {my['game']['state']}")

score_root = g["christmas_scene"].SCORE_ROOT
lit = [g["_my_stage"].GetPrimAtPath(f"{score_root}/Gift{i}/On").GetAttribute("visibility").Get() == "inherited"
       for i in range(len(objs))]
check("score_gifts_light_up", all(lit), f"桌子正面的禮物盒亮起來 {lit}")

# 2. 夾著停在籃子上方不算分（夾出籃子的那個扣回來）
grab(0)
score0 = my["game"]["score"]
check("taking_out_of_basket_unscores", score0 == len(objs) - 1, f"夾出來後分數 {score0}")
move_to((c[0], c[1], 0.332))
move_to((c[0], c[1], TZ + GOAL["height"] + objs[0]["size"][2] + 0.052))
step(90)
check("hold_above_basket_no_score", my["game"]["score"] == score0 and my["attached"] is not None)
set_curl(0.0, 15)
step(120)

# 4. 靠近減速：在方塊正上方用固定的手速往下壓，記錄手臂跟手的比例
set_curl(0.0, 5)
xy = np.array(objs[0]["xy"])
move_to((xy[0], xy[1], 0.352))
g["_my_place_object"](0, xy)
step(30)
top = pose(0)[2] + objs[0]["size"][2] / 2
slow_far, slow_near = [], []
for k in range(240):                                       # 手每一步往下 0.2 cm（約 12 cm/s）
    hand = hand + np.array([0.0, -0.002, 0.0])
    step()
    tip_gap = tcp()[2] - g["MY_ASSIST_TIP_BELOW"] - top
    (slow_far if tip_gap > 0.12 else slow_near if 0.0 < tip_gap < 0.02 else []).append(my["slow"])
    if tip_gap < -0.01:
        break
up = []
for k in range(60):
    hand = hand + np.array([0.0, 0.002, 0.0])
    step()
    up.append(my["slow"])
check("slowdown_near_object", slow_far and slow_near and min(slow_far) > 0.99 and max(slow_near) < 0.7,
      f"遠 {min(slow_far or [0]):.2f} / 貼近 {max(slow_near or [1]):.2f}")
check("full_speed_moving_away", min(up) > 0.99, f"往上 {min(up):.2f}")

# 6. 一局：開始時物體放回原位、分數歸零、開始計時；時間到就結束、結果凍結
step(1)
send(event="start_game")
step(30)
gm = my["game"]
back = all(np.linalg.norm(pose(i)[:2] - np.array(o["xy"])) < 0.02 for i, o in enumerate(objs))
check("start_game_resets", gm["state"] == "playing" and gm["score"] == 0 and back and gm["elapsed"] > 0,
      f"狀態 {gm['state']} 分數 {gm['score']} 物體歸位 {back} 已過 {gm['elapsed']:.2f} 秒")
gm["duration"] = gm["elapsed"] + 0.5                       # 不用真的等 60 秒
step(60)
check("round_ends_when_time_is_up", gm["state"] == "finished" and (gm["result"] or {}).get("reason") == "time",
      f"狀態 {gm['state']} 結果 {gm['result']}")

# 7. 空白鍵暫停了模擬：launch_mm_gripper.py 每一圈呼叫 my_resume_if_paused()，模擬馬上繼續、按鍵轉給手勢端
import omni.timeline  # noqa: E402
tl = omni.timeline.get_timeline_interface()
sock.setblocking(False)


def latest_telem():
    """把收到的遙測全部讀掉，回傳最新一筆（前面累積的太多時，接收緩衝滿了新的會被丟掉，所以先清一次）"""
    last = None
    while True:
        try:
            msg = json.loads(sock.recv(65535))
        except BlockingIOError:
            return last
        last = msg if msg.get("type") == "telem" else last


latest_telem()
presses0 = my["space_presses"]
tl.pause()
app.update()
was_paused = not tl.is_playing() and not tl.is_stopped()
resumed = g["my_resume_if_paused"]()
t0 = tl.get_current_time()
step(20)
telem = latest_telem()
check("space_pause_auto_resumes", was_paused and resumed and tl.is_playing() and tl.get_current_time() > t0
      and my["space_presses"] == presses0 + 1 and (telem or {}).get("space") == presses0 + 1
      and not g["my_resume_if_paused"](),
      f"暫停 {was_paused} 繼續 {resumed} 播放中 {tl.is_playing()} 遙測 space {(telem or {}).get('space')}")

# 8. 聖誕小鎮：小火車跟著模擬時間繞圈（寫在主題圖層，不影響物理）
train = g["_my_stage"].GetPrimAtPath(g["christmas_scene"].TRAIN_PATH)
angle0 = train.GetAttribute("xformOp:rotateZ").Get() if train else None
step(30)
angle1 = train.GetAttribute("xformOp:rotateZ").Get() if train else None
check("christmas_train_moves", angle0 is not None and angle1 is not None and abs(angle1 - angle0) > 0.5,
      f"小火車角度 {angle0} -> {angle1}")

# 9. 放進籃子輔助：籃子 +y 那面牆外 3 cm、比牆高的地方放手（沒有輔助會砸在牆上）
send(event="reset_game")
step(30)
score0 = my["game"]["score"]
grab(0)
held = my["attached"] is not None
d = c + np.array([0.0, GOAL["half"] + GOAL["wall"] + 0.03])
move_to((d[0], d[1], 0.332))
move_to((d[0], d[1], TZ + GOAL["height"] + objs[0]["size"][2] + 0.03))
set_curl(0.0, 15)
guided = my["drop"] is not None
step(150)
move_to((d[0], d[1], 0.352))
step(20)
check("drop_guide_into_basket", held and guided and my["game"]["score"] > score0,
      f"夾住 {held} 導向 {guided} 分數 {score0}->{my['game']['score']} 物體 {np.round(pose(0), 3)}")

# 10. 搖桿模式：封包每 3 步才來一個，手臂每一步都要前進、速度平順（用 hand 差分時一頓一頓的）
move_to((0.50, 0.10, 0.30))                                 # 往上 15 cm 還在最高點（0.50）下面
zs = []
for k in range(90):
    if k % 3 == 0:
        send(vel=[0.0, 0.10, 0.0])                          # 往上 10 cm/s
    app.update()
    zs.append(float(my["target_pos"][2]))
dz = np.diff(zs)[40:]
steady = dz.mean() > 0 and dz.min() > 0.7 * dz.mean() and dz.max() < 1.3 * dz.mean()
step(10, clutch=False)
check("rate_velocity_is_smooth", steady, f"每步 {dz.min() * 1000:.2f}~{dz.max() * 1000:.2f} mm（平均 {dz.mean() * 1000:.2f}）")

# 11. 疊起來 / 籃子後方
def put(i, xyz):
    view.set_world_poses(positions=np.array([xyz], float), orientations=np.array([objs[i]["quat"]], float),
                         indices=np.array([i]))
    view.set_velocities(np.zeros((1, 6)), indices=np.array([i]))


send(event="reset_game")
step(30)
move_to((0.60, 0.20, 0.45))
z = TZ
for i in (1, 0, 2):                                         # 圓柱 -> 方塊 -> 長條（最上面）
    put(i, (c[0], c[1], z + objs[i]["size"][2] / 2 + 0.002))
    z += objs[i]["size"][2] + 0.002
step(120)
top = pose(2)[2]
check("stacked_three_all_score", my["game"]["score"] == 3 and top > TZ + 0.19,
      f"分數 {my['game']['score']} 最上面高 {top - TZ:.3f} m")
send(event="reset_game")
step(30)
behind = (c[0] - GOAL["half"] - GOAL["wall"] - 0.08, c[1], objs[0]["size"][2] / 2 + 0.003)
put(0, behind)
step(150)
check("off_table_behind_basket_no_score", my["game"]["score"] == 0 and pose(0)[2] > TZ,
      f"分數 {my['game']['score']} 物體 {np.round(pose(0), 3)}（要被放回桌上）")

# 12. 夾取範圍：偏 9 cm
send(event="reset_game")
step(30)
grab(1, off=(0.09, 0.0))
wide = my["attached"] is not None and pose(1)[2] > TZ + objs[1]["size"][2] / 2 + 0.05
check("grab_wide_offset", wide, f"夾住 {my['attached'] is not None} 圓柱高 {pose(1)[2] - TZ:.3f}")
set_curl(0.0, 15)
step(60)

# 13. 最左邊、最左後角放手
WS_MIN = g["MY_WS_MIN"]
for label, xy in (("far_left", (c[0], WS_MIN[1] - 0.05)), ("far_left_back", (WS_MIN[0] - 0.05, WS_MIN[1] - 0.05))):
    send(event="reset_game")
    step(30)
    grab(0)
    held = my["attached"] is not None
    move_to((xy[0], xy[1], 0.36), timeout=360)            # 到不了：手臂停在邊界上
    reached = tcp().copy()
    set_curl(0.0, 15)
    step(150)
    move_to((0.55, 0.0, 0.40), timeout=300)
    step(20)
    check(f"drop_at_{label}_scores", held and my["game"]["score"] == 1,
          f"夾住 {held} 放手位置 {np.round(reached, 3)} 分數 {my['game']['score']} 物體 {np.round(pose(0), 3)}")

# 14. 手臂推到最前面 / 最後面（靠近底座、低）之後還能左右移動（沿著可達範圍的邊界滑過去，不會卡住）
send(event="reset_game")
step(30)
for label, start, out in (("front", (0.70, 0.10, 0.25), (1.0, 0.0, 0.0)), ("back_low", (0.30, -0.20, TZ + 0.06), (-1.0, 0.0, 0.0))):
    move_to(start, timeout=400)
    move_to(np.array(start) + np.array(out) * 0.6, timeout=200)       # 往外推到底（到不了就停在邊界上）
    edge = tcp().copy()
    span = []
    for v in ((0.15, 0.0, 0.0), (-0.15, 0.0, 0.0)):                   # 右、左各推 1 秒
        p0 = tcp().copy()
        for _ in range(60):
            send(True, vel=v)
            app.update()
        send(True, vel=(0.0, 0.0, 0.0))
        step(20)
        span.append(tcp()[1] - p0[1])
    check(f"lateral_move_at_{label}_edge", span[0] > 0.06 and span[1] < -0.06,
          f"邊界 {np.round(edge, 3)} 往右 {span[0] * 100:+.1f} cm 往左 {span[1] * 100:+.1f} cm")
    hand = np.zeros(3)

# 5. NaN
check("no_nan", my.get("nan_count", 0) == 0, f"NaN {my.get('nan_count', 0)} 次")

ok = all(results.values())
print(f"[RESULT] {'PASS' if ok else 'FAIL'} {sum(results.values())}/{len(results)}", json.dumps(results, ensure_ascii=False))
sock.close()
g["_my_sock"].close()
simulation_app.close()
sys.exit(0 if ok else 1)
