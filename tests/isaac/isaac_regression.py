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
#  15. 一局結束後手臂輪流表演（先寫字、再跳舞、再寫字；跳舞不碰到禮物）；下一位開始時停下來回原位。專業模式的試跳 / 停止
#  16. 手臂寫字（預設 CLAWSMAS）：左右置中、每一筆留下筆跡、不碰到禮物；寫完筆跡慢慢消失，寫到一半換成跳舞也慢慢消失
#  17. 輕輕握拳（手指只彎 30%，手形判斷成握拳）：照樣夾得住、搬得走，夾爪合到碰到物體，手臂不會被推走
#  18. 「準備好了」（教學結束）：手臂回到初始關節角度、視角回到初始視角
#  19. 新手教學的這一步、「準備好了」傳到 Isaac（螢幕 1 的提示卡）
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
FIST = [False]                          # 手勢端判斷成握拳：grasp 至少 0.6（輕輕握也算夾，同 MapperConfig.fist_grasp）
results = {}


def check(name, ok, detail=""):
    results[name] = bool(ok)
    print(f"[CHECK] {'PASS' if ok else 'FAIL'} {name} {detail}")


def send(clutch=True, event=None, vel=None, tutorial=None, stage=None):
    seq[0] += 1
    msg = {"type": "cmd", "seq": seq[0], "t": time.time(), "sid": 11, "clutch": clutch, "clutch_id": 1,
           "hand": [float(v) for v in hand],
           "grip": {f: [CURL[f] ** EXPO, (CURL[f] * 0.8) ** EXPO] for f in "ABC"},
           "grasp": max((CURL["A"] + CURL["B"]) / 2, 0.6 if FIST[0] else 0.0),
           "cam_orbit": 0.0, "cam_zoom": 0.0, "paused": False, "event": event, "event_id": seq[0] if event else 0}
    if vel is not None:
        msg["vel"] = [float(v) for v in vel]
    if tutorial is not None:
        msg["tutorial"] = tutorial
    if stage is not None:
        msg["stage"] = stage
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
    for _ in range(120):                                   # 物體在籃子裡停穩才算分（圓柱會滾一下）
        step()
        if my["game"]["score"] > score0:
            break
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

# 15. 一局結束（結果畫面：手勢端沒握離合）輪流表演：先寫字，寫完換跳舞，跳完一輪再寫；下一位開始時停下來、回原位、姿態還原
rot0 = my["target_rot"].copy()
obj0 = [pose(i) for i in range(len(objs))]
step(120, clutch=False)
first = my["dance"]["style"] if my["dance"] is not None else None
planned = my["dance"] is not None and my["dance"]["plan"] is not None
d = my["dance"]
if planned:                                                # 快轉：這一次寫完了（不用真的等 40 秒）-> 換跳舞
    d["plan_t0"] = d["t"] - d["plan"].total - g["MY_WRITE_PAUSE_SEC"] - 0.1
step(clutch=False)
second = my["dance"]["style"] if my["dance"] is not None else None
trace, grips = [], []
for k in range(600):                                       # 10 秒
    step(clutch=False)
    if k >= 180:                                           # 接到舞步之後
        trace.append(tcp().copy())
        grips.append(float(my["grip_cmd"]["A"][0]))
trace = np.array(trace)
moved = max(np.linalg.norm(pose(i) - p0) for i, p0 in enumerate(obj0))
check("dance_after_round", my["dance"] is not None and my["dance"]["style"] == "dance"
      and np.ptp(trace[:, 1]) > 0.2 and np.ptp(trace[:, 2]) > 0.02
      and trace[:, 2].min() > TZ + 0.25 and max(grips) > 0.5 and moved < 0.01,
      f"左右 {np.ptp(trace[:, 1]) * 100:.0f} cm 上下 {np.ptp(trace[:, 2]) * 100:.0f} cm 最低離桌 {(trace[:, 2].min() - TZ) * 100:.0f} cm "
      f"拍手 {max(grips):.2f} 禮物移動 {moved * 100:.1f} cm")
my["dance"]["t"] = g["rules"].DANCE_LOOP_SEC                # 快轉：跳完一輪 -> 再寫字
step(clutch=False)
third = my["dance"]["style"] if my["dance"] is not None else None
check("round_end_writes_then_dances", first == "write" and planned and second == "dance" and third == "write",
      f"一開始 {first}，寫完之後 {second}，跳完一輪之後 {third}")
send(clutch=False, event="reset_game")
for _ in range(600):
    step(clutch=False)
    if not my["homing"] and my["dance"] is None:
        break
step(60, clutch=False)
check("dance_stops_and_goes_home", my["dance"] is None and not my["homing"] and np.allclose(my["target_rot"], rot0)
      and np.linalg.norm(tcp() - my["home_tcp"]) < 0.02,
      f"末端離原位 {np.linalg.norm(tcp() - my['home_tcp']) * 100:.1f} cm 姿態還原 {np.allclose(my['target_rot'], rot0)}")
# 專業模式「試跳」：不用等一局結束，手勢端握著離合也照跳；停止後回原位
send(event="dance_start")
ys = []
for _ in range(300):
    step()
    ys.append(tcp()[1])
tested = my["dance"] is not None and my["dance_test"] and np.ptp(ys) > 0.15
send(event="dance_stop")
for _ in range(600):
    step()
    if not my["homing"] and my["dance"] is None:
        break
step(30)
check("dance_test_start_stop", tested and my["dance"] is None and np.linalg.norm(tcp() - my["home_tcp"]) < 0.02
      and np.allclose(my["target_rot"], rot0),
      f"試跳 {tested}（左右 {np.ptp(ys) * 100:.0f} cm）停止後離原位 {np.linalg.norm(tcp() - my['home_tcp']) * 100:.1f} cm")
# 16. 寫字：試寫（預設 CLAWSMAS）-> 每一筆都留下筆跡、字左右置中、夾爪照著字走、禮物沒被碰到；
#     寫完停一下筆跡慢慢變細變暗、消失後清掉；寫到一半換成跳舞，筆跡也慢慢消失
def wait_home():
    for _ in range(600):
        step()
        if not my["homing"] and my["dance"] is None:
            break


def plan_t():
    return my["dance"]["t"] - my["dance"]["plan_t0"]


def trail_width():
    return float(g["_my_trail"].GetWidthsAttr().Get()[0])


obj0 = [pose(i) for i in range(len(objs))]
send(event="write_start")
errs = []
for _ in range(30):
    step()
plan = my["dance"]["plan"]
while plan_t() < plan.pen_end + 0.2:
    step()
    _, pen, _, _, _ = plan.pose(plan_t())
    if pen:
        errs.append(np.linalg.norm(tcp() - my["target_pos"]))
n_strokes = len(my["trail"])
pts = sum(len(q) for _, q in my["trail"])
ys = np.array([q[1] for _, stroke in my["trail"] for q in stroke])
mid_y = 0.5 * (ys.min() + ys.max())
moved = max(np.linalg.norm(pose(i) - p0) for i, p0 in enumerate(obj0))
counts = g["_my_trail"].GetCurveVertexCountsAttr().Get()
check(f"write_{plan.text.replace(' ', '_').lower()}_leaves_trail", n_strokes == plan.n_strokes and pts > 150 and max(errs) < 0.015
      and abs(mid_y - g["MY_WRITE_CENTER_Y"]) < 0.01 and moved < 0.01 and my["trail_fade"] is None
      and counts is not None and len(counts) == plan.n_strokes,
      f"筆畫 {n_strokes}/{plan.n_strokes} 點 {pts} 夾爪離字最多 {max(errs) * 1000:.1f} mm "
      f"字的中間 y = {mid_y * 100:.1f} cm 禮物移動 {moved * 100:.1f} cm")
hold, fade_sec = g["MY_TRAIL_HOLD_SEC"], g["MY_TRAIL_FADE_SEC"]
while plan_t() < plan.pen_end + hold - 0.2:
    step()
held = len(my["trail"]) == n_strokes and my["trail_fade"] is None and abs(trail_width() - g["MY_TRAIL_WIDTH"]) < 1e-6
while my["trail_fade"] is None or my["trail_fade"] < 0.5 * fade_sec:
    step()
half = trail_width() / g["MY_TRAIL_WIDTH"]
t_fade = plan_t()
while my["trail"] and plan_t() < t_fade + fade_sec:
    step()
gone = not my["trail"] and my["trail_fade"] is None and abs(trail_width() - g["MY_TRAIL_WIDTH"]) < 1e-6
still_writing = my["dance"] is not None and my["dance"]["style"] == "write"
check("write_trail_fades_after_writing", held and 0.2 < half < 0.8 and gone and still_writing,
      f"寫完 {hold:.1f} 秒內留著 {held}，消失到一半粗細 {half:.2f} 倍，{fade_sec:.0f} 秒內清掉 {gone}")
send(event="dance_stop")
wait_home()
send(event="write_start")
while my["dance"] is None or my["dance"].get("plan") is None or len(my["trail"]) < 3:
    step()
partial = len(my["trail"])
send(event="dance_start")                   # 寫到一半換成跳舞
step(5)
fading = my["trail_fade"] is not None and my["dance"]["style"] == "dance"
t_switch = my["dance"]["t"]
while my["trail"] and my["dance"]["t"] - t_switch < fade_sec + 0.5:
    step()
gone = not my["trail"] and my["trail_fade"] is None
send(event="dance_stop")
wait_home()
check("write_trail_fades_when_switching", partial >= 3 and fading and gone and my["dance"] is None,
      f"寫了 {partial} 筆換成跳舞：開始消失 {fading}，消失完清掉 {gone}")

# 17. 輕輕握拳：手指彎曲度只有 30%（套夾爪曲線 2.0 後夾爪指令只剩 9%），手勢端判斷成握拳送 grasp 0.6
#     -> 夾得住；夾住後夾爪合到碰到物體（不是張開著讓物體浮在中間）；搬起來、往旁邊移 12 cm 都不會掉，手臂不會被夾爪推走
set_curl(0.0, 5)
step(20)
o = 0
xy = np.array(objs[o]["xy"])
move_to((xy[0], xy[1], 0.352))
g["_my_place_object"](o, xy)
step(30)
p0 = pose(o)
move_to((p0[0], p0[1], p0[2] + objs[o]["size"][2] / 2 - 0.083))
set_curl(0.3)
FIST[0] = True
step(40)
held = my["attached"] is not None
lift_to = np.array([p0[0], p0[1], 0.34])
up = move_to(lift_to)
side = move_to(lift_to + np.array([0.0, 0.12, 0.0]))
step(60)
drift = np.linalg.norm(tcp() - (lift_to + np.array([0.0, 0.12, 0.0])))
closed = float(np.mean(list(g["_my_measured_gripper"]().values())))     # 三爪各自碰到物體就停（物體偏的那邊先碰到）
cmd_grip = CURL["A"] ** EXPO
carried = my["attached"] is not None and np.linalg.norm(pose(o)[:2] - tcp()[:2]) < 0.05
FIST[0] = False
set_curl(0.0, 10)
step(60)
check("loose_fist_grabs_and_carries", held and closed > 0.25 and up and side and carried and drift < 0.01
      and my["attached"] is None,
      f"夾住 {held} 夾爪平均合到 {closed:.2f}（指令只有 {cmd_grip:.2f}）搬起來 {up} 往旁邊 {side} 還夾著 {carried} 手臂偏 {drift * 1000:.1f} mm")
g["_my_place_object"](o, xy)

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
    _pos, _vel = g["_my_object_states"]()
    check(f"drop_at_{label}_scores", held and my["game"]["score"] == 1,
          f"夾住 {held} 放手位置 {np.round(reached, 3)} 分數 {my['game']['score']} 物體 {np.round(pose(0), 3)} "
          f"速度 {np.linalg.norm(_vel[0][:3]):.3f} 末端 {np.round(tcp(), 3)} 籃子計時 {my['game']['timers'].get(0)}")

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

# 18. 「準備好了」（教學結束，手勢端送 home）：手臂回到初始關節角度、視角回到初始視角
cam = g["my_cam"]
cam.update(azim=cam["azim"] + 70.0, dist=cam["dist"] * 1.3)
g["_my_apply_camera"]()
q_arm = lambda: np.asarray(g["robot"].get_joint_positions(joint_indices=g["_my_arm_idx"]), float)
q_off = np.abs(q_arm() - my["q_home"]).max()
send(clutch=False, event="home")
for _ in range(900):
    step(clutch=False)
    if not my["homing"]:
        break
step(120, clutch=False)
q_err = np.degrees(np.abs(q_arm() - my["q_home"]).max())
cam_ok = abs(cam["azim"] - g["MY_ORBIT_AZIM_DEG"]) < 1e-6 and abs(cam["dist"] - g["MY_ORBIT_DIST"]) < 1e-6 \
    and abs(cam["elev"] - g["MY_ORBIT_ELEV_DEG"]) < 1e-6
check("ready_resets_arm_and_view", np.degrees(q_off) > 10 and q_err < 2.0 and cam_ok
      and np.linalg.norm(tcp() - my["home_tcp"]) < 0.01,
      f"回原位前關節差 {np.degrees(q_off):.0f}° 之後 {q_err:.2f}° 末端離原位 {np.linalg.norm(tcp() - my['home_tcp']) * 100:.1f} cm 視角 {cam_ok}")

# 19. 新手教學：手勢端送來的這一步存起來給螢幕 1 的教學卡；不在教學（沒帶）就清掉
tut = {"index": 2, "total": 8, "title": "移動手臂，讓夾爪到物體正上方", "hint": "手往左右、上下、前後移動試試看", "done": False}
shown = ready = None
for _ in range(10):                                        # 只送帶教學的封包（step() 會送沒帶的）
    send(clutch=False, tutorial=tut, stage="tutorial")
    app.update()
    shown = my["tutorial"]
for _ in range(10):
    send(clutch=False, stage="ready")
    app.update()
    ready = my["stage"]
step(3, clutch=False)
check("tutorial_reaches_isaac", shown == tut and ready == "ready" and my["tutorial"] is None and my["stage"] is None,
      f"收到 {shown}、{ready} 之後 {my['tutorial']}、{my['stage']}")

# 20. 兩個手勢程式同時開著（之前開的沒關）：舊的停在「準備好了」、新的在校正。只聽新的：
#     「準備好了！」卡片不會一閃一閃，Isaac 視窗的空白鍵也只轉給新的；舊的收到 busy
def send_as(s, sid, stage):
    seq[0] += 1
    s.sendto(json.dumps({"type": "cmd", "seq": seq[0], "t": time.time(), "sid": sid, "clutch": False, "clutch_id": 0,
                         "hand": [0, 0, 0], "grip": None, "cam_orbit": 0, "cam_zoom": 0, "paused": True,
                         "event": None, "event_id": 0, "stage": stage}).encode(), ("127.0.0.1", PORT))


old_sock, new_sock = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(2))
old_sock.setblocking(False)
for _ in range(10):
    send_as(old_sock, 501, "ready")
    app.update()
stages = []
for _ in range(120):
    send_as(old_sock, 501, "ready")
    send_as(new_sock, 502, "calib")
    app.update()
    stages.append(my["stage"])
busy = 0
while True:
    try:
        data = old_sock.recv(65535)
    except (BlockingIOError, OSError):
        break
    busy += json.loads(data).get("type") == "busy"
check("two_gesture_programs_newest_wins", set(stages) == {"calib"} and busy > 0,
      f"stage {sorted(set(map(str, stages)))} 舊程式收到 busy {busy} 次")
old_sock.close()
new_sock.close()

# 5. NaN
check("no_nan", my.get("nan_count", 0) == 0, f"NaN {my.get('nan_count', 0)} 次")

ok = all(results.values())
print(f"[RESULT] {'PASS' if ok else 'FAIL'} {sum(results.values())}/{len(results)}", json.dumps(results, ensure_ascii=False))
sock.close()
g["_my_sock"].close()
simulation_app.close()
sys.exit(0 if ok else 1)
