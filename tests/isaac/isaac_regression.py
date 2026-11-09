# ============================================================
# Isaac Sim headless 回歸測試（mm_gripper）：不經過相機，直接送 UDP 指令，檢查整個遊戲流程
#
#   ./tests/isaac/run_isaac_regression.sh            # 用這個跑（會清掉 conda 環境變數、跑完收掉 Isaac）
#
# 改了夾爪 / 物理 / 夾取輔助 / 籃子 / 物體之後跑一次（約 4 分鐘）。檢查項目：
#   1. 夾取 + 籃子：三種物體各一次（手只握一半、夾爪偏 3 cm、握完馬上抬）-> 搬過籃子牆 -> 放開 -> 得分
#   2. 夾著停在籃子正上方不算分
#   3. 物體外框：外框 group 註冊成功；夾爪對準時綠框、夾住時琥珀色框、放開後沒有外框；物體本身的顏色不變
#   4. 靠近減速：夾爪往物體頂面壓下去時，手臂跟手的比例會降下來；往上離開時全速
#   5. 物理模擬沒有出現 NaN
#   6. 掃碼換禮物：送 gift 指令把方塊外觀換成 GLB -> 原本的 prim 隱形、顯示用 Mesh 跟著剛體走、質量 / 碰撞 / 縮放不變、
#      換過之後照樣夾得起來；復原後 prim 恢復可見、顯示用 Mesh 消失
# 結果印在最後的 [RESULT]，全部通過時結束碼 = 0。
# 不是 pytest 收集的測試（需要 Isaac Sim 的 python.sh），pytest 只跑 tests/test_*.py。
# ============================================================

import json
import os
import socket
import struct
import sys
import time
import zlib

from isaacsim import SimulationApp

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 50690
simulation_app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, UsdGeom, UsdPhysics  # noqa: E402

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


GIFT = [None]                           # 跟 gesture_controller 一樣：每個封包都帶著同一個 gift，直到 Isaac 回 ack


def send(clutch=True):
    seq[0] += 1
    msg = {"type": "cmd", "seq": seq[0], "t": time.time(), "sid": 11, "clutch": clutch, "clutch_id": 1,
           "hand": [float(v) for v in hand],
           "grip": {f: [CURL[f] ** EXPO, (CURL[f] * 0.8) ** EXPO] for f in "ABC"},
           "grasp": (CURL["A"] + CURL["B"]) / 2,
           "cam_orbit": 0.0, "cam_zoom": 0.0, "paused": False, "event": None, "event_id": 0}
    if GIFT[0] is not None:
        msg["gift"] = GIFT[0]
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
    """Isaac 端記錄的外框狀態（Kit 沒有讀回 selection group 的函式）；換過外觀時是 (狀態, 顯示用 Mesh 路徑)"""
    st = g["_my_outline_state"].get(i, "idle")
    return st[0] if isinstance(st, tuple) else st


def grab(i, off=(0.0, 0.0), curl=(0.5, 0.5, 0.3)):
    """回到原位放好物體 -> 偏 off 套下去 -> 握 curl（0.2 秒）-> 馬上抬起。回傳 (對準時的外框, 夾住後的外框, 夾住後的顏色)"""
    set_curl(0.0, 5)
    step(20)
    xy = np.array(objs[i]["xy"])
    move_to((xy[0], xy[1], 0.40))
    g["_my_place_object"](i, xy)
    step(30)
    p = pose(i)
    move_to((p[0] + off[0], p[1] + off[1], p[2] + objs[i]["size"][2] / 2 - 0.035))
    step(10)
    o_ready = outline(i)
    set_curl(dict(zip("ABC", curl)))
    step(10)
    o_held, c_held = outline(i), color(i)
    move_to((p[0] + off[0], p[1] + off[1], 0.38))
    return o_ready, o_held, c_held


step(120, clutch=False)
step(10)

# 1. 夾取 + 籃子（3. 外框一起看）
gids = g["_my_outline_gid"]
check("outline_groups_registered", gids.get("ready", 0) > 0 and gids.get("held", 0) > 0 and gids["ready"] != gids["held"],
      f"{gids}")
c = GOAL["center"]
for i, o in enumerate(objs):
    base = np.array(o["color"])
    score0 = my["game"]["score"]
    o_ready, o_held, c_held = grab(i, off=(0.03, 0.0))
    held = my["attached"] is not None
    move_to((c[0], c[1], 0.38))
    move_to((c[0], c[1], TZ + GOAL["height"] + o["size"][2] + 0.05))
    set_curl(0.0, 15)
    for _ in range(150):
        step()
    move_to((c[0], c[1], 0.40))
    step(20)
    check(f"basket_{o['name']}", held and my["game"]["score"] > score0, f"夾住 {held} 分數 {score0}->{my['game']['score']}")
    if i == 0:
        check("outline_ready_then_held", o_ready == "ready" and o_held == "held", f"對準 {o_ready} / 夾住 {o_held}")
        check("outline_cleared_after_release", outline(i) == "idle", f"放開後 {outline(i)}")
        check("object_color_unchanged", np.allclose(c_held, base, atol=1e-3) and np.allclose(color(i), base, atol=1e-3),
              f"{np.round(base, 2)} / 夾住時 {np.round(c_held, 2)}")

# 2. 夾著停在籃子上方不算分
score0 = my["game"]["score"]
grab(0)
move_to((c[0], c[1], 0.38))
move_to((c[0], c[1], TZ + GOAL["height"] + objs[0]["size"][2] + 0.10))
step(90)
check("hold_above_basket_no_score", my["game"]["score"] == score0 and my["attached"] is not None)
set_curl(0.0, 15)
step(120)

# 4. 靠近減速：在方塊正上方用固定的手速往下壓，記錄手臂跟手的比例
set_curl(0.0, 5)
xy = np.array(objs[0]["xy"])
move_to((xy[0], xy[1], 0.40))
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

# 6. 掃碼換禮物：換外觀不換物理
sys.path.insert(0, MM)
import glb_mesh  # noqa: E402


def _png(width=4, height=4, rgb=(200, 30, 30)):
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def send_gift(gift, want_ack):
    GIFT[0] = gift
    for _ in range(600):
        step()
        if g["_my_gifts"].ack >= want_ack and not g["_my_gifts"].pending:
            break
    GIFT[0] = None
    step(5)


gift_file = os.path.join(ROOT, "tests", "isaac", "_gift_regression.glb")
with open(gift_file, "wb") as f:
    f.write(glb_mesh.save_glb(glb_mesh.textured_box(_png(), (1.0, 0.5, 2.0))))
cube_prim = stage.GetPrimAtPath(objs[0]["path"])
visual_path = "/World/mm_gripper/gifts/cube"


def physics_signature():
    xf = UsdGeom.Xformable(cube_prim)
    return (cube_prim.GetTypeName(), float(UsdPhysics.MassAPI(cube_prim).GetMassAttr().Get()),
            cube_prim.HasAPI(UsdPhysics.CollisionAPI), cube_prim.HasAPI(UsdPhysics.RigidBodyAPI),
            [str(op.GetOpName()) for op in xf.GetOrderedXformOps()],
            round(float(UsdGeom.Cube(cube_prim).GetSizeAttr().Get()), 6),
            tuple(round(float(v), 6) for v in np.asarray(view.get_masses()).reshape(-1)))


sig0 = physics_signature()
send_gift({"id": 1, "op": "apply", "target": "cube", "url": "file://" + gift_file, "label": "測試禮物",
           "fit": "uniform", "job": "regression"}, 1)
sw = g["_my_gifts"]
visual = stage.GetPrimAtPath(visual_path)
check("gift_applied", sw.ack == 1 and sw.last and sw.last["ok"] and visual.IsValid() and visual.IsA(UsdGeom.Mesh)
      and len(UsdGeom.Mesh(visual).GetPointsAttr().Get()) == 24 and my["gifts"] == {"cube": "測試禮物"},
      f"ack {sw.ack} last {sw.last} visual {visual.IsValid()} gifts {my['gifts']}")
check("gift_original_hidden", UsdGeom.Imageable(cube_prim).ComputeVisibility() == UsdGeom.Tokens.invisible,
      f"visibility {UsdGeom.Imageable(cube_prim).ComputeVisibility()}")
check("gift_physics_unchanged", physics_signature() == sig0, f"{sig0} -> {physics_signature()}")

# 顯示用 Mesh 跟著剛體：把方塊放到別的位置，Mesh 的世界位置要跟上（方塊中心 + 貼桌面的位移）
xy = np.array([0.52, 0.12])
g["_my_place_object"](0, xy)
step(20)
p0 = pose(0)
world = UsdGeom.Xformable(visual).ComputeLocalToWorldTransform(0)
mesh_pts = [world.Transform(Gf.Vec3d(pt)) for pt in UsdGeom.Mesh(visual).GetPointsAttr().Get()]
mesh_min = min(pt[2] for pt in mesh_pts)
mesh_xy = np.array([[pt[0], pt[1]] for pt in mesh_pts]).mean(axis=0)
# 方塊可能帶著一點 yaw 落地，所以用「離中心的距離 <= 方塊半對角線」這種不受旋轉影響的條件
far = max(np.linalg.norm(np.array([pt[0], pt[1], pt[2]]) - p0) for pt in mesh_pts)
check("gift_visual_follows_body", np.linalg.norm(mesh_xy - p0[:2]) < 0.003 and abs(mesh_min - (p0[2] - 0.0405)) < 0.004
      and far <= 0.0405 * np.sqrt(3) + 0.002,
      f"mesh xy {np.round(mesh_xy, 3)} body {np.round(p0[:2], 3)}; mesh bottom {mesh_min:.3f} body bottom {p0[2] - 0.0405:.3f}; "
      f"farthest point {far:.4f} (limit {0.0405 * np.sqrt(3):.4f})")

# 換過外觀照樣夾得起來（夾取輔助看的是剛體，不是 Mesh）
score0 = my["game"]["score"]
o_ready, o_held, _ = grab(0, off=(0.03, 0.0))
held_after_swap = my["attached"] is not None
c = GOAL["center"]
move_to((c[0], c[1], 0.38))
move_to((c[0], c[1], TZ + GOAL["height"] + objs[0]["size"][2] + 0.05))
set_curl(0.0, 15)
for _ in range(150):
    step()
move_to((c[0], c[1], 0.40))
step(20)
check("gift_still_graspable", held_after_swap and my["game"]["score"] > score0 and o_ready == "ready" and o_held == "held",
      f"夾住 {held_after_swap} 分數 {score0}->{my['game']['score']} 外框 {o_ready}/{o_held}")

send_gift({"id": 2, "op": "restore", "target": None}, 2)
check("gift_restored", sw.ack == 2 and not stage.GetPrimAtPath(visual_path).IsValid()
      and UsdGeom.Imageable(cube_prim).ComputeVisibility() == UsdGeom.Tokens.inherited and my["gifts"] == {}
      and physics_signature() == sig0,
      f"ack {sw.ack} visual {stage.GetPrimAtPath(visual_path).IsValid()} visibility "
      f"{UsdGeom.Imageable(cube_prim).ComputeVisibility()} labels {my['gifts']} physics_same {physics_signature() == sig0}")
os.remove(gift_file)

# 5. NaN
check("no_nan", my.get("nan_count", 0) == 0, f"NaN {my.get('nan_count', 0)} 次")

ok = all(results.values())
print(f"[RESULT] {'PASS' if ok else 'FAIL'} {sum(results.values())}/{len(results)}", json.dumps(results, ensure_ascii=False))
sock.close()
g["_my_sock"].close()
simulation_app.close()
sys.exit(0 if ok else 1)
