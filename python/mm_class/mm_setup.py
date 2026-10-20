# ============================================================
# mm_class 專用初始化（取代 fr3_setup.py；場景只有手臂時用這份）
#
# fr3_setup.py 是給夾取實驗用的：會處理桌上物體的碰撞近似 / 高摩擦材質、取消夾爪碰撞體的
# Instanceable……mm_demo.usd 只剩手臂，這些都不需要。本檔只做手勢遊戲需要的事：
#   1. 停掉舊的 callback / 鍵盤訂閱 / 視窗 / UDP socket（重跑不會疊加）
#   2. 停用（只在 session layer，不改 mm_demo.usd 檔案）場景裡的殘留物：
#      - 物體刪掉後留下的「空殼剛體」：有 RigidBodyAPI 但底下沒有任何幾何 / 碰撞體
#        （PhysX 會一直模擬它們往下掉，還會報 negative mass 警告）
#      - 其他測試腳本留下的標記（_grasp_point_test_markers、_npz_grasp_viz）
#   3. 建立 World / Articulation，手臂回到初始姿態、夾爪張開
#   4. 定義 mm_isaac_arm_control.py 需要的共用變數：
#      robot / world / ROBOT_PRIM_PATH / ARM_JOINT_NAMES / ARM_JOINT_LIMITS_DEG / _set_joint_targets
#
# 使用方式：Script Editor 執行本檔 -> 再執行 mm_isaac_arm_control.py
#          （launch_mm_game.py / run_mm_game.sh 會自動依序執行）
# ============================================================

import numpy as np
import carb.input
import omni.appwindow
import omni.timeline
import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics

from isaacsim.core.api import World
from isaacsim.core.prims import Articulation

# ------------------------------------------------------------
# 0. 參數
# ------------------------------------------------------------
ROBOT_PRIM_PATH = "/World/fr3"

# 手臂初始姿態 (度)，fr3_joint1 ~ 7；None = 用場景 USD 裡存的姿態
HOME_ARM_DEG = None
HOME_GRIPPER_OPEN = True

# 停用場景殘留物（只寫在 session layer，存檔不會帶走；想永久清掉請在 Stage 面板刪除後存檔）
DISABLE_EMPTY_RIGID_BODIES = True
DISABLE_PRIMS = ["/World/_grasp_point_test_markers", "/World/_npz_grasp_viz"]

RENDER_MODE = "RealTimePathTracing"   # 場景存檔時若停在 Path Tracing，強制改回即時模式（同 fr3_setup.py）

# ------------------------------------------------------------
# 1. 清除殘留狀態
# ------------------------------------------------------------
_input_iface = carb.input.acquire_input_interface()
_keyboard = omni.appwindow.get_default_app_window().get_keyboard()

for _n in ("_fr3_physics_sub", "_ik_physics_sub", "_auto_physics_sub", "_mm_physics_sub"):
    _sub = globals().get(_n)
    if _sub is not None:
        try:
            _sub.unsubscribe()
        except Exception:
            pass
    globals()[_n] = None

for _n in ("_fr3_kb_sub", "_ik_kb_sub", "_auto_kb_sub"):
    _sub = globals().get(_n)
    if _sub is not None:
        try:
            _input_iface.unsubscribe_to_keyboard_events(_keyboard, _sub)
        except Exception:
            pass
    globals()[_n] = None

for _n in ("fr3_window", "ik_window", "auto_window", "mm_window"):
    _w = globals().get(_n)
    if _w is not None:
        try:
            _w.visible = False
            _w.destroy()
        except Exception:
            pass
    globals()[_n] = None

if globals().get("_mm_sock") is not None:          # 不關掉的話重跑 mm_isaac_arm_control.py 會綁不到埠
    try:
        _mm_sock.close()
    except Exception:
        pass
    _mm_sock = None

for _n in ("ik_targets_deg", "ik_state", "auto", "grip", "world", "robot", "mm"):
    globals().pop(_n, None)

timeline = omni.timeline.get_timeline_interface()
timeline.stop()                    # 以下對場景的改動都要在 Stop 狀態做（Play 中改會讓 physics view 失效）

_old_world = World.instance()
if _old_world is not None:
    _old_world.clear_instance()

stage = omni.usd.get_context().get_stage()

# 渲染模式
_render_root = stage.GetPrimAtPath("/Render")
if _render_root.IsValid():
    for _p in Usd.PrimRange(_render_root):
        _a = _p.GetAttribute("omni:rtx:rendermode")
        if _a.IsValid() and _a.Get() != RENDER_MODE:
            _a.Set(RENDER_MODE)
            print(f"[渲染模式] {_p.GetPath()} -> {RENDER_MODE}")

if not stage.GetPrimAtPath(ROBOT_PRIM_PATH).IsValid():
    print("[錯誤] 找不到手臂，/World 底下有：", [str(c.GetPath()) for c in stage.GetPrimAtPath("/World").GetChildren()])
    raise RuntimeError(f"ROBOT_PRIM_PATH 無效: {ROBOT_PRIM_PATH}")


# ------------------------------------------------------------
# 2. 停用場景殘留物（session layer）
# ------------------------------------------------------------
def _is_empty_rigid_body(prim):
    """有 RigidBodyAPI，但整棵子樹沒有任何幾何、也沒有碰撞體 = 物體被刪掉後留下的空殼"""
    if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        return False
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Gprim) or p.HasAPI(UsdPhysics.CollisionAPI):
            return False
    return True


def disable_leftovers():
    targets = []
    if DISABLE_EMPTY_RIGID_BODIES:
        for child in stage.GetPrimAtPath("/World").GetChildren():
            if str(child.GetPath()) != ROBOT_PRIM_PATH and _is_empty_rigid_body(child):
                targets.append(child)
    for path in DISABLE_PRIMS:
        p = stage.GetPrimAtPath(path)
        if p.IsValid():
            targets.append(p)
    if not targets:
        return
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for p in targets:
            p.SetActive(False)
    print(f"[場景] 停用 {len(targets)} 個殘留 prim（只在這次執行，不改場景檔）：",
          ", ".join(p.GetName() for p in targets))


disable_leftovers()

# ------------------------------------------------------------
# 3. World / 機器人
# ------------------------------------------------------------
world = World(stage_units_in_meters=1.0)
robot = Articulation(prim_paths_expr=ROBOT_PRIM_PATH, name="fr3_robot")
world.scene.add(robot)
world.reset()
timeline.play()
print("[初始化] DOF:", robot.dof_names)

ARM_JOINT_NAMES = [f"fr3_joint{i}" for i in range(1, 8)]
GRIPPER_JOINT_NAMES = [
    "A_1_Joint", "A_2_Joint", "A_3_Joint",
    "B_1_Joint", "B_2_Joint", "B_3_Joint",
    "C_2_Joint", "C_3_Joint",
]
OPEN_POSITION = {
    "A_1_Joint": -45.0, "A_2_Joint": -45.0, "A_3_Joint": 45.0,
    "B_1_Joint": 45.0, "B_2_Joint": -45.0, "B_3_Joint": 45.0,
    "C_2_Joint": -45.0, "C_3_Joint": 45.0,
}
_FR3_LIMITS_FALLBACK_DEG = {
    "fr3_joint1": (-157.2, 157.2), "fr3_joint2": (-102.2, 102.2),
    "fr3_joint3": (-166.2, 166.2), "fr3_joint4": (-174.3, -8.7),
    "fr3_joint5": (-160.8, 160.8), "fr3_joint6": (31.2, 258.8),
    "fr3_joint7": (-172.8, 172.8),
}


def _read_arm_joint_limits_deg():
    try:
        lim = np.asarray(robot.get_dof_limits(), dtype=float).reshape(-1, len(robot.dof_names), 2)[0]
        return {n: tuple(float(v) for v in np.rad2deg(lim[robot.dof_names.index(n)])) for n in ARM_JOINT_NAMES}
    except Exception as e:
        print(f"[限位] 讀取 articulation 限位失敗（{e}），改用 FR3 官方數值")
        return dict(_FR3_LIMITS_FALLBACK_DEG)


ARM_JOINT_LIMITS_DEG = _read_arm_joint_limits_deg()


def _set_joint_targets(name_value_dict, degrees=True):
    names = list(name_value_dict.keys())
    values = np.array(list(name_value_dict.values()), dtype=np.float32)
    if degrees:
        values = np.deg2rad(values)
    robot.set_joint_position_targets(values, joint_indices=np.array([robot.dof_names.index(n) for n in names]))


def get_current_arm_angles_deg():
    idx = np.array([robot.dof_names.index(n) for n in ARM_JOINT_NAMES])
    return np.rad2deg(np.asarray(robot.get_joint_positions(joint_indices=idx)).reshape(-1))


def print_current_arm_as_home():
    """印出目前手臂角度，貼到 HOME_ARM_DEG 就能設成初始姿態"""
    print("HOME_ARM_DEG =", [round(float(v), 2) for v in get_current_arm_angles_deg()])


# ------------------------------------------------------------
# 4. 初始姿態（位置 + 速度 + 驅動目標 + default state 一起設，驅動才不會把手臂拉去別的角度）
# ------------------------------------------------------------
def apply_home_pose():
    num_dof = len(robot.dof_names)
    q = np.asarray(robot.get_joint_positions(), dtype=np.float32).reshape(1, num_dof).copy()
    if HOME_ARM_DEG is not None:
        assert len(HOME_ARM_DEG) == 7, "HOME_ARM_DEG 需要 7 個角度"
        for n, v in zip(ARM_JOINT_NAMES, HOME_ARM_DEG):
            lo, hi = ARM_JOINT_LIMITS_DEG[n]
            q[0, robot.dof_names.index(n)] = np.deg2rad(np.clip(v, lo, hi))
    if HOME_GRIPPER_OPEN:
        for n in GRIPPER_JOINT_NAMES:
            if n in robot.dof_names:
                q[0, robot.dof_names.index(n)] = np.deg2rad(OPEN_POSITION[n])
    zeros = np.zeros_like(q)
    robot.set_joints_default_state(positions=q, velocities=zeros)
    robot.set_joint_positions(q)
    robot.set_joint_velocities(zeros)
    robot.set_joint_position_targets(q)
    robot.set_joint_velocity_targets(zeros)
    print("[初始化] 手臂初始姿態 (度):", [round(float(v), 2) for v in get_current_arm_angles_deg()])


apply_home_pose()
print("[初始化] 完成。接著執行 mm_isaac_arm_control.py")
