# ============================================================
# mm_class 手勢遙控 —— Isaac Sim 端（貼進 Script Editor，或由 launch_mm_game.py 執行）
#
# 接收 gesture_controller.py 送來的 UDP 指令，用 Task-Space DLS Jacobian IK
# 讓 FR3 末端 (TCP) 照著指令移動，姿態維持「啟動當下的姿態」（夾爪朝下）：
#   右手 握拳 jx / jy -> 末端水平速度（左右 / 前後，「前」= 遠離鏡頭，跟著視角轉）
#   右手 食指 jz      -> 末端垂直速度（上升 / 下降）
#   左手 cam_orbit / cam_zoom -> 遊戲相機 /World/game 繞著工作空間中心環繞 / 放大縮小
# 並在場景裡放一顆「金幣」，末端碰到就得分（5 分鐘計時），分數 / 位置回傳給相機 HUD。
#
# 安全機制：
#   - 指令中斷超過 MM_WATCHDOG_SEC（相機程式關掉 / 當掉 / 網路斷）-> 速度歸零停住
#   - 目標點限制在工作空間方塊 MM_WS_MIN ~ MM_WS_MAX 與可達球內（不會撞地、不會拉直手臂到奇異點）
#   - 目標點最多領先實際末端 MM_MAX_LEAD（手臂被卡住時目標不會越跑越遠，鬆開後不會暴衝）
#   - 速度有加速度限制，搖桿突然推到底也是平順起步
#
# 前置需求：mm_setup.py（或 fr3_setup.py）已經跑過（robot / ARM_JOINT_NAMES / ARM_JOINT_LIMITS_DEG），而且在 Play 狀態。
# 跟 fr3_ik_keyboard_control.py / fr3_ik_auto_pick.py 會搶同一組關節目標，本檔啟動時會停掉它們的 callback。
# ============================================================

import json
import math
import os
import socket
import time

import numpy as np
import omni.physx
import omni.timeline
import omni.ui as ui
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, Vt

from isaacsim.core.prims import SingleRigidPrim

# ------------------------------------------------------------
# 0. 參數
# ------------------------------------------------------------
MM_BIND_HOST = "0.0.0.0"      # 手勢程式在別台電腦時也收得到；只在本機用可改 "127.0.0.1"
MM_CMD_PORT = 50555           # 要跟 mm_protocol.py 的 CMD_PORT 一致
MM_WATCHDOG_SEC = 0.5         # 超過這麼久沒收到指令就停住（手勢端會以 30 Hz 持續送心跳）
MM_TELEM_HZ = 15.0

# 右手「前」= 遠離鏡頭、「右」= 畫面右邊：方向跟著左手轉的視角一起轉（見下面「環繞視角」），
# 不管從哪個角度看，推前就是往畫面裡面走。

MM_MAX_SPEED_XY = 0.18        # 搖桿推到底的末端水平速度 (m/s)
MM_MAX_SPEED_Z = 0.15         # 油門推到底的末端垂直速度 (m/s)
MM_MAX_ACCEL = 0.8            # 速度變化上限 (m/s^2)
MM_MAX_LEAD = 0.12            # 末端被撞開 / 撐不住離目標超過這麼遠，才把目標拉回末端附近（保險用）。
                              # 平常不拖目標：手臂往下垂時目標若跟著被拖下去會越垂越低
MM_STALL_LEAD = 0.03          # 末端落後目標超過這麼多 = 手臂跟不上（接近奇異姿態 / 被擋住），
                              # 該方向停止推進並回報「到達邊界」，不要悶著不動又不說原因
MM_HOME_SPEED = 0.25          # 回原位時目標點移動速度 (m/s)

# 工作空間（世界座標，TCP 點；mm_demo.usd 手臂基座在原點）
MM_WS_MIN = np.array([0.25, -0.45, 0.12])
MM_WS_MAX = np.array([0.75, 0.45, 0.70])
# 可達限制：夾爪固定朝下時，腕部中心（fr3_joint6 附近）在 TCP 上方約 0.21 m，真正會拉直手臂的是
# 「肩 -> 腕部中心」的距離，所以球面限制套在腕部中心，不是 TCP（套在 TCP 上，工作空間的前緣 / 上緣
# 其實到不了，手臂在邊緣會接近奇異點、跟不上目標並往旁邊漂）
MM_REACH_CENTER = np.array([0.0, 0.0, 0.333])   # fr3_joint2 (肩) 的位置
MM_WRIST_OFFSET = np.array([0.0, 0.0, 0.21])    # 腕部中心 - TCP（夾爪朝下）
MM_REACH_RADIUS = 0.78                          # 肩到腕部中心的上限（實測各高度往外推，約 0.786~0.806 開始跟不上）
MM_REACH_MIN_RADIUS = 0.34                      # 下限：低處往基座收，腕部離肩約 0.30 時手臂折到底跟不上
# 貼近地面時手臂接近水平伸直，重力力矩超過肩關節 j2 上限 (87 Nm)，手臂撐不住會往下垂
# （實測 z=0.12 往外伸到 0.764 開始落後；z>=0.20 都沒有這個問題），所以低處的上限再縮小
MM_LOW_REACH_Z = 0.20                           # 低於這個高度開始縮小
MM_LOW_REACH_RADIUS = 0.75                      # 在工作空間最低處 (MM_WS_MIN z) 的上限

# ---- IK（同 fr3_ik_keyboard_control.py 的 DLS 方法）----
# 控制點：依序找第一個存在的剛體 (名稱, 控制點相對該剛體的偏移)。
#   優先用 fr3_hand_tcp 本身：PhysX jacobian 的線速度列是對「質心」而不是連桿原點，
#   用 fr3_hand + 偏移換算會有幾公分的誤差（有限差分量過，hand_tcp 直接用最準）。
MM_EE_CANDIDATES = (
    ("fr3_hand_tcp", np.zeros(3)),
    ("fr3_hand", np.array([0.0, 0.0, 0.1034])),        # 舊場景沒有 hand_tcp 剛體時的備案
)
MM_EE_JAC_INDEX = None        # None = 自動（body_names 索引 - 1，固定基座的 jacobian 不含 base link）
MM_KP_POS = 6.0
MM_KP_ROT = 4.0
MM_MAX_LIN_VEL = 0.4          # IK 末端線速度上限 (m/s)
MM_MAX_ANG_VEL = 1.0          # IK 末端角速度上限 (rad/s)
MM_DLS_DAMPING = 0.05
MM_NULLSPACE_GAIN = 0.5       # 零空間：把多出來的那 1 個自由度拉回初始關節角，手肘才不會越玩越歪
MM_MAX_JOINT_LEAD_DEG = 6.0   # 關節目標最多超前實際角度多少（anti-windup：手臂被擋住時目標不會一直累積）
# 關節驅動的 damping 很大（mm_demo.usd 是 6000），只給位置目標的話「速度目標 = 0」，damping 會一直
# 抵抗運動、腕關節 (12 Nm) 力矩飽和，手臂往前推會往下掉；所以同時把 IK 的 dq 當速度目標送出去。
MM_SET_VELOCITY_TARGETS = True

# ---- 遊戲 ----
MM_GAME_ENABLED = True
MM_GAME_DURATION = 300.0      # 一局幾秒（5 分鐘；模擬時間，暫停模擬計時也暫停）
MM_COIN_HIT_RADIUS = 0.06     # TCP 離金幣中心多近算吃到 (m)
MM_COIN_MIN_DIST = 0.15       # 新金幣離目前末端至少多遠
MM_COIN_BOX_MIN = np.array([0.32, -0.38, 0.25])   # 金幣出現範圍（避開桌上的物體）
MM_COIN_BOX_MAX = np.array([0.70, 0.38, 0.60])

MM_SHOW_TARGET_MARKER = True  # 鼠尾草綠小球 = 目前的目標點
MM_SHOW_WORKSPACE = True      # 工作空間方塊的線框
MM_MARKER_ROOT = "/World/mm_game"

# ---- 環繞視角（左手控制）----
# 相機 /World/game 永遠看著工作空間中心（手臂可動範圍的正中間），用球座標描述位置：
#   方位角 azim：0 = 鏡頭在手臂前方 (+X) 往基座看，往右環繞 = 角度增加（鏡頭往 +Y 那側移動）
#   仰角 elev：鏡頭高過中心幾度（固定）；距離 dist：放大 = 拉近
# 相機寫在 session layer：存場景檔不會帶走，Viewport 用滑鼠拖也不會跟手勢打架。
MM_GAME_CAMERA_PATH = "/World/game"
MM_ORBIT_CENTER = None                 # None = 工作空間方塊 MM_WS_MIN ~ MM_WS_MAX 的中心
MM_ORBIT_AZIM_DEG = 0.0                # 初始方位角
MM_ORBIT_ELEV_DEG = 15.0               # 仰角：稍微俯視，看得出前後深度
MM_ORBIT_DIST = 1.8                    # 初始距離 (m)
MM_ORBIT_DIST_RANGE = (0.9, 3.2)       # 放大 / 縮小的範圍 (m)
MM_ORBIT_SPEED_DEG = 75.0              # 左手推到底的環繞速度 (°/s)
MM_ORBIT_INVERT = False                # True：手往右 = 畫面往右轉（鏡頭往左繞）
MM_ZOOM_SPEED = 0.9                    # 推到底時距離每秒縮放 e^0.9 ≈ 2.5 倍
MM_ORBIT_SMOOTH_SEC = 0.12             # 視角速度的平滑時間常數，起步 / 停止不會頓
MM_GAME_CAMERA_FOCAL = 18.0            # 焦距 (mm)，越小視野越廣
MM_USE_GAME_CAMERA = True              # 啟動時把 Viewport 切到遊戲相機

# ------------------------------------------------------------
# 1. 清掉舊的 callback / socket / 視窗（重跑本檔不會疊加）
# ------------------------------------------------------------
for _n in ("_mm_physics_sub", "_ik_physics_sub", "_auto_physics_sub", "_fr3_physics_sub"):
    _sub = globals().get(_n)
    if _sub is not None:
        try:
            _sub.unsubscribe()
        except Exception:
            pass
        if _n != "_mm_physics_sub":
            print(f"[MM] 停掉 {_n}（其他控制腳本的 callback 會跟手勢控制搶關節目標）")
    globals()[_n] = None

if globals().get("_mm_sock") is not None:
    try:
        _mm_sock.close()
    except Exception:
        pass
    _mm_sock = None

if globals().get("mm_window") is not None:
    try:
        mm_window.visible = False
        mm_window.destroy()
    except Exception:
        pass
    mm_window = None

if "robot" not in globals() or "ARM_JOINT_NAMES" not in globals():
    raise RuntimeError("[MM] 找不到 robot / ARM_JOINT_NAMES，請先執行 mm_setup.py")
if not omni.timeline.get_timeline_interface().is_playing():
    print("[MM] ⚠️ 模擬不是 Play 狀態，按下 ▶ Play 之後控制才會開始")

_mm_stage = omni.usd.get_context().get_stage()


# ------------------------------------------------------------
# 2. 四元數小工具（w, x, y, z；名稱加 _mm_ 前綴，避免蓋掉其他腳本的同名函式）
# ------------------------------------------------------------
def _mm_quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _mm_quat_to_rotmat(q):
    w, x, y, z = np.asarray(q, dtype=float) / (np.linalg.norm(q) + 1e-12)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _mm_rot_error(q_target, q_current):
    w, x, y, z = q_current
    q_err = _mm_quat_mul(q_target, np.array([w, -x, -y, -z]))
    if q_err[0] < 0:
        q_err = -q_err
    return 2.0 * q_err[1:4]


def _mm_skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


# ------------------------------------------------------------
# 3. 末端連桿 / Jacobian 索引 / 初始狀態
# ------------------------------------------------------------
_mm_arm_idx = np.array([robot.dof_names.index(n) for n in ARM_JOINT_NAMES])
_mm_lim = np.deg2rad(np.array([ARM_JOINT_LIMITS_DEG[n] for n in ARM_JOINT_NAMES]))   # (7, 2)

_mm_body_names = list(getattr(robot, "body_names", []) or [])
_mm_robot_root = globals().get("ROBOT_PRIM_PATH", "/World/fr3")
_mm_ee_name, _mm_ee_offset = next(((n, off) for n, off in MM_EE_CANDIDATES if n in _mm_body_names),
                                  (None, None))
if _mm_ee_name is None:
    raise RuntimeError(f"[MM] body_names 裡找不到 {[n for n, _ in MM_EE_CANDIDATES]}: {_mm_body_names}")
_mm_jac_idx = MM_EE_JAC_INDEX if MM_EE_JAC_INDEX is not None else \
    max(_mm_body_names.index(_mm_ee_name) - 1, 0)

_mm_ee_paths = [str(p.GetPath()) for p in _mm_stage.Traverse()
                if p.GetName() == _mm_ee_name and str(p.GetPath()).startswith(_mm_robot_root)]
if not _mm_ee_paths:
    raise RuntimeError(f"[MM] 場景裡找不到 {_mm_ee_name}")
_mm_ee = SingleRigidPrim(prim_path=_mm_ee_paths[0])
print(f"[MM] 控制點剛體 {_mm_ee_paths[0]}，jacobian 索引 {_mm_jac_idx}")


def _mm_read_tcp():
    """回傳 (TCP 世界位置, 姿態四元數 wxyz, 控制點相對剛體原點的世界向量)"""
    pos, rot = _mm_ee.get_world_pose()
    pos, rot = np.asarray(pos, dtype=float), np.asarray(rot, dtype=float)
    r_off = _mm_quat_to_rotmat(rot) @ _mm_ee_offset
    return pos + r_off, rot, r_off


def _mm_reach_dist(p):
    return float(np.linalg.norm(p + MM_WRIST_OFFSET - MM_REACH_CENTER))


def _mm_reach_limit(p):
    """TCP 在 p 時，肩到腕部中心距離的上限（低處線性縮小到 MM_LOW_REACH_RADIUS）"""
    if p[2] >= MM_LOW_REACH_Z:
        return MM_REACH_RADIUS
    t = min((MM_LOW_REACH_Z - p[2]) / max(MM_LOW_REACH_Z - MM_WS_MIN[2], 1e-6), 1.0)
    return MM_REACH_RADIUS - t * (MM_REACH_RADIUS - MM_LOW_REACH_RADIUS)


def _mm_move_target(p, delta):
    """逐軸移動目標點；會超出方塊或往可達球外推的那一軸就停住（像撞牆），
    不會像投影回球面那樣沿著球面滑（推上升卻往後退，玩家會覺得莫名其妙）。
    回傳 (新位置, 各軸是否被擋住)"""
    q = p.copy()
    hit = np.zeros(3, dtype=bool)
    for i in np.argsort(-np.abs(delta)):        # 先走位移大的軸
        if delta[i] == 0.0:
            continue
        cand = q.copy()
        cand[i] = np.clip(cand[i] + delta[i], MM_WS_MIN[i], MM_WS_MAX[i])
        if cand[i] != q[i] + delta[i]:
            hit[i] = True
        d_new, d_old = _mm_reach_dist(cand), _mm_reach_dist(q)
        over_new, over_old = d_new - _mm_reach_limit(cand), d_old - _mm_reach_limit(q)
        if (over_new > 0 and over_new > over_old) or (d_new < MM_REACH_MIN_RADIUS and d_new < d_old):
            hit[i] = True
            continue
        q = cand
    return q, hit


def _mm_clamp_workspace(p):
    """回傳 (限制後的點, 各軸是否頂到方塊邊界, 頂到可達球面時的外法向量或 None)"""
    q = np.clip(p, MM_WS_MIN, MM_WS_MAX)
    hit = np.abs(q - p) > 1e-9
    d = q + MM_WRIST_OFFSET - MM_REACH_CENTER
    n = np.linalg.norm(d)
    normal = None
    if n > MM_REACH_RADIUS:
        normal = d / n
        q = MM_REACH_CENTER + normal * MM_REACH_RADIUS - MM_WRIST_OFFSET
    return q, hit, normal


mm = {
    "q_cmd": None,                # 關節目標 (rad, 7)；第一次 physics step 再讀，確保在 Play 狀態
    "q_home": None,
    "home_tcp": None,
    "target_pos": None,
    "target_rot": None,
    "vel": np.zeros(3),
    "limit": np.zeros(3, dtype=bool),
    "cmd": {"jx": 0.0, "jy": 0.0, "jz": 0.0, "active": False, "paused": False},
    "cmd_t": -1e9,                # 最後收到指令的時間 (time.monotonic)
    "cmd_count": 0,
    "peer": None,                 # 手勢程式的位址（遙測回傳到這裡）
    "sid": None,                  # 手勢程式的 session id（重開手勢程式會換）
    "last_event_id": None,
    "homing": False,
    "enabled": True,              # 面板上可以暫停接收
    "telem_t": 0.0,
    "game": {"state": "off", "score": 0, "time_left": MM_GAME_DURATION, "coin": None, "best": 0},
}
_mm_rng = np.random.default_rng()

# ------------------------------------------------------------
# 4. 場景標記：目標點小球、金幣、工作空間線框（純視覺，沒有碰撞 / 物理）
# ------------------------------------------------------------
def _mm_sphere(path, radius, color, opacity=1.0):
    sp = UsdGeom.Sphere.Define(_mm_stage, path)
    sp.CreateRadiusAttr(radius)
    sp.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*color)]))
    sp.CreateDisplayOpacityAttr(Vt.FloatArray([opacity]))
    UsdGeom.XformCommonAPI(sp.GetPrim()).SetTranslate(Gf.Vec3d(0, 0, -10))   # 先藏在地板下
    return sp.GetPrim()


def _mm_set_pos(prim, p):
    if prim is not None:
        with Usd.EditContext(_mm_stage, _mm_stage.GetSessionLayer()):
            UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(*[float(v) for v in p]))


def _mm_set_visible(prim, visible):
    img = UsdGeom.Imageable(prim)
    img.MakeVisible() if visible else img.MakeInvisible()


def _mm_build_markers():
    """建立 / 重用場景標記，全部寫在 session layer：存場景檔（Ctrl+S）時不會被帶進 mm_demo.usd。
    ⚠️ 不能用 RemovePrim 先刪再建：模擬執行中刪 prim 會讓 PhysX 重新解析場景，robot 的
    physics view 跟著失效（_physics_view 不見），手臂就再也動不了。舊版存進場景檔的
    /World/mm_game 也一樣用 Define 原地重用（session layer 的設定會蓋過去），不要的就隱藏。"""
    with Usd.EditContext(_mm_stage, _mm_stage.GetSessionLayer()):
        return _mm_build_markers_impl()


def _mm_build_markers_impl():
    UsdGeom.Xform.Define(_mm_stage, MM_MARKER_ROOT)
    # 莫蘭迪色系：目標點 = 鼠尾草綠、金幣 = 赭金（場景打光很亮，比 HUD 的沙色深一點才顯眼）
    target = _mm_sphere(f"{MM_MARKER_ROOT}/target", 0.012, (0.655, 0.710, 0.612), 0.85)
    coin = _mm_sphere(f"{MM_MARKER_ROOT}/coin", 0.03, (0.722, 0.576, 0.353))   # #B8935A 赭金：強光下也不會發白
    _mm_set_visible(target, MM_SHOW_TARGET_MARKER)
    _mm_set_visible(coin, MM_GAME_ENABLED)
    curves = UsdGeom.BasisCurves.Define(_mm_stage, f"{MM_MARKER_ROOT}/workspace")
    _mm_set_visible(curves.GetPrim(), MM_SHOW_WORKSPACE)
    if MM_SHOW_WORKSPACE:
        lo, hi = MM_WS_MIN, MM_WS_MAX
        c = [np.array([x, y, z]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
        curves.CreateTypeAttr(UsdGeom.Tokens.linear)
        curves.CreateCurveVertexCountsAttr(Vt.IntArray([2] * len(edges)))
        curves.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, c[i])) for e in edges for i in e]))
        curves.CreateWidthsAttr(Vt.FloatArray([0.003]))
        curves.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        curves.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.580, 0.663, 0.722)]))   # 霧藍
    return (target if MM_SHOW_TARGET_MARKER else None), (coin if MM_GAME_ENABLED else None)


_mm_target_prim, _mm_coin_prim = _mm_build_markers()


def _mm_look_at_matrix(eye, target):
    """相機的世界變換：USD 相機朝自己的 -Z 看、+Y 朝上"""
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)),
                                   Gf.Vec3d(0.0, 0.0, 1.0))
    return view.GetInverse()


def _mm_orbit_center():
    return np.asarray(MM_ORBIT_CENTER, float) if MM_ORBIT_CENTER is not None else (MM_WS_MIN + MM_WS_MAX) / 2.0


mm_cam = {"azim": MM_ORBIT_AZIM_DEG, "elev": MM_ORBIT_ELEV_DEG, "dist": MM_ORBIT_DIST,
          "orbit_v": 0.0, "zoom_v": 0.0, "op": None}


def _mm_camera_eye():
    az, el = math.radians(mm_cam["azim"]), math.radians(mm_cam["elev"])
    d = mm_cam["dist"]
    return _mm_orbit_center() + d * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def _mm_control_axes():
    """右手搖桿的世界方向：(前 = 遠離鏡頭的水平方向, 右 = 畫面右邊)，跟著方位角轉"""
    az = math.radians(mm_cam["azim"])
    fwd = np.array([-math.cos(az), -math.sin(az), 0.0])
    right = np.array([-math.sin(az), math.cos(az), 0.0])
    return fwd, right


def _mm_control_yaw_deg():
    return (mm_cam["azim"] + 180.0) % 360.0


def _mm_apply_camera():
    if mm_cam["op"] is None:
        return
    with Usd.EditContext(_mm_stage, _mm_stage.GetSessionLayer()):
        mm_cam["op"].Set(_mm_look_at_matrix(_mm_camera_eye(), _mm_orbit_center()))


def _mm_build_game_camera():
    with Usd.EditContext(_mm_stage, _mm_stage.GetSessionLayer()):
        cam = UsdGeom.Camera.Define(_mm_stage, MM_GAME_CAMERA_PATH)
        cam.GetFocalLengthAttr().Set(MM_GAME_CAMERA_FOCAL)
        cam.GetHorizontalApertureAttr().Set(20.955)
        cam.GetVerticalApertureAttr().Set(20.955 * 9.0 / 16.0)
        cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 100.0))
        xf = UsdGeom.Xformable(cam.GetPrim())
        xf.ClearXformOpOrder()       # 蓋過場景檔裡舊的相機變換（之前存檔存進去的 /World/game）
        mm_cam["op"] = xf.AddTransformOp(opSuffix="mmOrbit")
    _mm_apply_camera()
    if MM_USE_GAME_CAMERA:
        try:
            from omni.kit.viewport.utility import get_active_viewport
            vp = get_active_viewport()
            if vp is not None:
                vp.camera_path = MM_GAME_CAMERA_PATH
                print(f"[MM] Viewport 切到遊戲相機 {MM_GAME_CAMERA_PATH}（環繞中心 {np.round(_mm_orbit_center(), 2)}）")
        except Exception as e:
            print(f"[MM] 切換 Viewport 相機失敗（{e}），可從 Viewport 左上的相機選單手動選 game")


def mm_reset_camera():
    """視角回到初始方位 / 距離"""
    mm_cam.update(azim=MM_ORBIT_AZIM_DEG, elev=MM_ORBIT_ELEV_DEG, dist=MM_ORBIT_DIST, orbit_v=0.0, zoom_v=0.0)
    _mm_apply_camera()
    print("[MM] 視角重設")


def _mm_camera_step(dt, orbit_cmd, zoom_cmd):
    """左手指令（-1~1 的速度）-> 平滑 -> 更新方位角 / 距離；沒在動就不寫 USD"""
    a = 1.0 - math.exp(-dt / max(MM_ORBIT_SMOOTH_SEC, 1e-3))
    sign = -1.0 if MM_ORBIT_INVERT else 1.0
    mm_cam["orbit_v"] += a * (sign * orbit_cmd * MM_ORBIT_SPEED_DEG - mm_cam["orbit_v"])
    mm_cam["zoom_v"] += a * (zoom_cmd * MM_ZOOM_SPEED - mm_cam["zoom_v"])
    if abs(mm_cam["orbit_v"]) < 0.05 and abs(mm_cam["zoom_v"]) < 1e-3:
        mm_cam["orbit_v"] = mm_cam["zoom_v"] = 0.0
        return
    mm_cam["azim"] = (mm_cam["azim"] + mm_cam["orbit_v"] * dt) % 360.0
    lo, hi = MM_ORBIT_DIST_RANGE
    mm_cam["dist"] = float(np.clip(mm_cam["dist"] * math.exp(-mm_cam["zoom_v"] * dt), lo, hi))   # 放大 = 拉近
    _mm_apply_camera()


_mm_build_game_camera()


# ------------------------------------------------------------
# 5. 遊戲
# ------------------------------------------------------------
def _mm_spawn_coin(tcp):
    for _ in range(200):
        p = _mm_rng.uniform(MM_COIN_BOX_MIN, MM_COIN_BOX_MAX)
        if (np.linalg.norm(p - tcp) >= MM_COIN_MIN_DIST
                and MM_REACH_MIN_RADIUS + 0.03 < _mm_reach_dist(p) < _mm_reach_limit(p) - 0.03):
            break
    g = mm["game"]
    g["coin"] = p
    _mm_set_pos(_mm_coin_prim, p)


def mm_reset_game():
    g = mm["game"]
    if not MM_GAME_ENABLED:
        g["state"] = "off"
        return
    g.update(state="ready", score=0, time_left=MM_GAME_DURATION)
    tcp = mm["target_pos"] if mm["target_pos"] is not None else MM_WS_MIN
    _mm_spawn_coin(tcp)
    print("[MM] 遊戲重置：移動手臂開始計時")


def _mm_game_step(dt, tcp, moving):
    g = mm["game"]
    if g["state"] == "ready" and moving:
        g["state"] = "playing"
        print("[MM] 遊戲開始！")
    if g["state"] != "playing":
        return
    g["time_left"] = max(g["time_left"] - dt, 0.0)
    if g["coin"] is not None and np.linalg.norm(tcp - g["coin"]) < MM_COIN_HIT_RADIUS:
        g["score"] += 1
        print(f"[MM] 吃到金幣！分數 {g['score']}")
        _mm_spawn_coin(tcp)
    if g["time_left"] <= 0.0:
        g["state"] = "over"
        g["best"] = max(g["best"], g["score"])
        print(f"[MM] 時間到！得分 {g['score']}（最高 {g['best']}）")


# ------------------------------------------------------------
# 6. UDP
# ------------------------------------------------------------
_mm_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
    _mm_sock.bind((MM_BIND_HOST, MM_CMD_PORT))
except OSError as e:
    _mm_sock.close()
    _mm_sock = None
    raise RuntimeError(f"[MM] UDP 埠 {MM_CMD_PORT} 綁定失敗（{e}）。可能是之前的 Isaac Sim / 本腳本還開著，"
                       f"或改 MM_CMD_PORT（兩邊都要改）") from e
_mm_sock.setblocking(False)
print(f"[MM] 等待手勢指令 UDP {MM_BIND_HOST}:{MM_CMD_PORT}")


def mm_go_home():
    mm["homing"] = True
    print("[MM] 回原位")


def _mm_handle_event(msg):
    ev, eid = msg.get("event"), msg.get("event_id")
    if not ev or eid == mm["last_event_id"]:
        return
    mm["last_event_id"] = eid
    if ev == "home":
        mm_go_home()
    elif ev == "reset_game":
        mm_reset_game()
    elif ev == "reset_camera":
        mm_reset_camera()


def _mm_poll_udp():
    while True:
        try:
            data, addr = _mm_sock.recvfrom(4096)
        except (BlockingIOError, OSError):
            return
        try:
            msg = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            continue
        if not isinstance(msg, dict) or msg.get("type") != "cmd":
            continue
        if msg.get("sid") != mm["sid"]:
            # 新連上 / 手勢程式重開：事件編號重新計算，也不要重播連線前就送過的舊事件
            mm["sid"], mm["last_event_id"] = msg.get("sid"), msg.get("event_id")
        mm["peer"], mm["cmd_t"] = addr, time.monotonic()
        mm["cmd_count"] += 1
        mm["cmd"] = {k: float(msg.get(k, 0.0) or 0.0) for k in ("jx", "jy", "jz", "cam_orbit", "cam_zoom")}
        mm["cmd"]["active"] = bool(msg.get("active")) and not msg.get("paused")
        mm["cmd"]["paused"] = bool(msg.get("paused"))
        _mm_handle_event(msg)


def _mm_send_telem(tcp):
    if mm["peer"] is None:
        return
    g = mm["game"]
    msg = {
        "type": "telem",
        "tcp": [round(float(v), 4) for v in tcp],
        "target": [round(float(v), 4) for v in mm["target_pos"]],
        "limit": [bool(v) for v in mm["limit"]],
        "ws_min": MM_WS_MIN.tolist(), "ws_max": MM_WS_MAX.tolist(),
        "yaw_deg": _mm_control_yaw_deg(),
        "cam": {"azim": round(mm_cam["azim"], 1), "elev": round(mm_cam["elev"], 1), "dist": round(mm_cam["dist"], 2)},
        "homing": mm["homing"],
        "game": {"state": g["state"], "score": g["score"], "best": g["best"],
                 "time_left": round(g["time_left"], 1),
                 "coin": None if g["coin"] is None else [round(float(v), 4) for v in g["coin"]]},
    }
    try:
        _mm_sock.sendto(json.dumps(msg, separators=(",", ":")).encode("utf-8"), mm["peer"])
    except OSError:
        pass


# ------------------------------------------------------------
# 7. 每個 physics step
# ------------------------------------------------------------


def _mm_init_state():
    q = robot.get_joint_positions(joint_indices=_mm_arm_idx)
    if q is None:
        return False
    mm["q_cmd"] = np.asarray(q, dtype=float).reshape(-1)[:7].copy()
    mm["q_home"] = mm["q_cmd"].copy()
    tcp, rot, _ = _mm_read_tcp()
    mm["home_tcp"] = tcp.copy()
    mm["target_pos"] = _mm_clamp_workspace(tcp)[0]
    mm["target_rot"] = rot.copy()
    if not np.allclose(mm["target_pos"], tcp, atol=1e-3):
        print(f"[MM] ⚠️ 初始末端 {np.round(tcp, 3)} 在工作空間外，目標拉回 {np.round(mm['target_pos'], 3)}")
    mm_reset_game()
    print(f"[MM] 初始末端 {np.round(tcp, 3)}，控制開始")
    return True


def _mm_command_velocity(dt):
    c = mm["cmd"]
    alive = time.monotonic() - mm["cmd_t"] < MM_WATCHDOG_SEC
    if not (alive and c["active"] and mm["enabled"]):
        return np.zeros(3)
    jx, jy, jz = (float(np.clip(c[k], -1.0, 1.0)) for k in ("jx", "jy", "jz"))
    fwd, right = _mm_control_axes()
    return (jy * fwd + jx * right) * MM_MAX_SPEED_XY + np.array([0.0, 0.0, jz * MM_MAX_SPEED_Z])


def _mm_ik(tcp, rot, r_off, dt, v_ff):
    """v_ff：目標點本身的移動速度（前饋），少了它 P 控制會固定落後 v / KP"""
    pos_err = mm["target_pos"] - tcp
    rot_err = _mm_rot_error(mm["target_rot"], rot)
    v = v_ff + MM_KP_POS * pos_err
    n = np.linalg.norm(v)
    if n > MM_MAX_LIN_VEL:
        v *= MM_MAX_LIN_VEL / n
    w = np.clip(MM_KP_ROT * rot_err, -MM_MAX_ANG_VEL, MM_MAX_ANG_VEL)

    jac = robot.get_jacobians()
    if jac is None:
        return
    jac = np.asarray(jac)
    J = (jac[0, _mm_jac_idx] if jac.ndim == 4 else jac[_mm_jac_idx])[:, _mm_arm_idx].astype(float)
    J[:3] -= _mm_skew(r_off) @ J[3:]          # fr3_hand 原點的 jacobian 平移到 TCP 點

    J_pinv = J.T @ np.linalg.inv(J @ J.T + MM_DLS_DAMPING ** 2 * np.eye(6))
    dq = J_pinv @ np.concatenate([v, w])
    dq += (np.eye(7) - J_pinv @ J) @ (MM_NULLSPACE_GAIN * (mm["q_home"] - mm["q_cmd"]))
    q_meas = robot.get_joint_positions(joint_indices=_mm_arm_idx)
    q_new = mm["q_cmd"] + dq * dt
    if q_meas is not None:
        q_meas = np.asarray(q_meas, dtype=float).reshape(-1)[:7]
        lead = math.radians(MM_MAX_JOINT_LEAD_DEG)
        q_new = np.clip(q_new, q_meas - lead, q_meas + lead)
    mm["q_cmd"] = np.clip(q_new, _mm_lim[:, 0], _mm_lim[:, 1])
    robot.set_joint_position_targets(mm["q_cmd"].astype(np.float32), joint_indices=_mm_arm_idx)
    if MM_SET_VELOCITY_TARGETS:
        robot.set_joint_velocity_targets(dq.astype(np.float32), joint_indices=_mm_arm_idx)


def _mm_step(dt):
    if dt <= 0:
        dt = 1.0 / 60.0
    if mm["q_cmd"] is None:
        try:
            if not _mm_init_state():
                return
        except Exception as e:
            now = time.monotonic()
            if now - mm.get("init_err_t", -1e9) > 5.0:      # 每 5 秒提示一次，不要每幀洗版
                mm["init_err_t"] = now
                if "_physics_view" in str(e):
                    print("[MM] ❌ robot 的 physics view 已失效（模擬中場景被改動 / 刪了 prim / 重新 Play 過），"
                          "手臂無法控制。請依序重跑 mm_setup.py -> mm_isaac_arm_control.py")
                else:
                    print(f"[MM] 初始化失敗（{e}），持續重試中")
            return

    _mm_poll_udp()
    c = mm["cmd"]
    cam_alive = time.monotonic() - mm["cmd_t"] < MM_WATCHDOG_SEC and mm["enabled"] and not c.get("paused")
    _mm_camera_step(dt, c.get("cam_orbit", 0.0) if cam_alive else 0.0, c.get("cam_zoom", 0.0) if cam_alive else 0.0)
    tcp, rot, r_off = _mm_read_tcp()

    # ---- 目標點：回原位 or 搖桿速度積分 ----
    if mm["homing"]:
        d = mm["home_tcp"] - mm["target_pos"]
        n = np.linalg.norm(d)
        step = MM_HOME_SPEED * dt
        mm["target_pos"] = mm["home_tcp"].copy() if n <= step else mm["target_pos"] + d / n * step
        mm["vel"][:] = 0.0
        v_ff = np.zeros(3) if n <= step else d / n * MM_HOME_SPEED
        if n <= step:                           # 目標點到家就交還控制，手臂會自己收斂過去
            mm["homing"] = False
            print("[MM] 已回到原位")
        v_cmd = np.zeros(3)
    else:
        v_cmd = _mm_command_velocity(dt)
        dv = np.clip(v_cmd - mm["vel"], -MM_MAX_ACCEL * dt, MM_MAX_ACCEL * dt)
        mm["vel"] = mm["vel"] + dv
        # 卡住偵測：手臂已經落後目標 MM_STALL_LEAD，還往落後的方向推的那幾軸停止推進
        lag = mm["target_pos"] - tcp
        stalled = np.zeros(3, dtype=bool)
        if np.linalg.norm(lag) > MM_STALL_LEAD:
            stalled = (mm["vel"] * lag > 0) & (np.abs(lag) > MM_STALL_LEAD * 0.5)
            mm["vel"][stalled] = 0.0
        new_pos, hit = _mm_move_target(mm["target_pos"], mm["vel"] * dt)
        hit |= stalled
        mm["vel"][hit] = 0.0                    # 頂到邊界那一軸速度歸零，離開邊界時不會延遲
        mm["limit"] = hit & (np.abs(v_cmd) > 1e-6)
        mm["target_pos"] = new_pos
        v_ff = mm["vel"].copy()

    lead = mm["target_pos"] - tcp
    n = np.linalg.norm(lead)
    if n > MM_MAX_LEAD:
        mm["target_pos"] = tcp + lead / n * MM_MAX_LEAD
        v_ff = np.zeros(3)                      # 手臂跟不上：不要再加前饋

    _mm_ik(tcp, rot, r_off, dt, v_ff)
    _mm_game_step(dt, tcp, np.linalg.norm(v_cmd) > 1e-6)
    _mm_set_pos(_mm_target_prim, mm["target_pos"])

    now = time.monotonic()
    if now - mm["telem_t"] >= 1.0 / MM_TELEM_HZ:
        mm["telem_t"] = now
        _mm_send_telem(tcp)
        _mm_update_ui(tcp, now)


# ------------------------------------------------------------
# 8. 狀態面板
# ------------------------------------------------------------
def _mm_toggle_enabled():
    mm["enabled"] = not mm["enabled"]
    mm["vel"][:] = 0.0
    _mm_enable_btn.text = "暫停手勢輸入" if mm["enabled"] else "恢復手勢輸入"


def _mm_ui_color(hex_rgb):
    """'#RRGGBB' -> omni.ui 的 0xAABBGGRR"""
    h = hex_rgb.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return 0xFF000000 | (b << 16) | (g << 8) | r


# 莫蘭迪色系（跟相機畫面 HUD 同一組）
MM_UI = {k: _mm_ui_color(v) for k, v in {
    "ivory": "#EDE6DA", "stone": "#A9A39A", "sage": "#A7B59C", "rose": "#C9A39E",
    "mist": "#94A9B8", "sand": "#D8C4A2", "clay": "#C08A84", "bg": "#3B3836", "btn": "#4A4643", "btn_hover": "#5C5651",
}.items()}
_MM_STYLE = {
    "Window": {"background_color": MM_UI["bg"]},
    "Label": {"color": MM_UI["ivory"], "font_size": 15},
    "Label::title": {"color": MM_UI["stone"], "font_size": 13},
    "Button": {"background_color": MM_UI["btn"], "border_radius": 4, "margin": 2},
    "Button:hovered": {"background_color": MM_UI["btn_hover"]},
    "Button.Label": {"color": MM_UI["ivory"], "font_size": 14},
}

mm_window = ui.Window("MM 手勢遙控", width=440, height=300)
mm_window.frame.set_style(_MM_STYLE)
with mm_window.frame:
    with ui.VStack(spacing=4, height=0):
        _mm_lbl = {}
        for key, title in (("link", "連線"), ("arm", "右手 · 手臂"), ("cam", "左手 · 視角"), ("game", "遊戲")):
            with ui.HStack(height=22, spacing=8):
                ui.Label(title, name="title", width=78)
                _mm_lbl[key] = ui.Label("—", word_wrap=True)
        ui.Spacer(height=4)
        with ui.HStack(spacing=6, height=30):
            ui.Button("回原位", clicked_fn=mm_go_home)
            ui.Button("重設視角", clicked_fn=mm_reset_camera)
            ui.Button("重新開始遊戲", clicked_fn=mm_reset_game)
            _mm_enable_btn = ui.Button("暫停手勢輸入", clicked_fn=_mm_toggle_enabled)


def _mm_set_label(key, text, color):
    lbl = _mm_lbl[key]
    lbl.text = text
    lbl.set_style({"color": MM_UI[color]})


def _mm_update_ui(tcp, now):
    age = now - mm["cmd_t"]
    if mm["cmd_count"] == 0:
        _mm_set_label("link", f"等待手勢程式（UDP {MM_CMD_PORT}）", "stone")
    elif age < MM_WATCHDOG_SEC:
        paused = mm["cmd"].get("paused") or not mm["enabled"]
        _mm_set_label("link", f"已連線 {mm['peer'][0]}" + ("　輸入暫停中" if paused else ""), "stone" if paused else "sage")
    else:
        _mm_set_label("link", f"指令中斷 {age:.1f} 秒，手臂停住", "clay")
    c, g = mm["cmd"], mm["game"]
    edge = mm["limit"].any()
    _mm_set_label("arm", f"前後 {c['jy']:+.2f}  左右 {c['jx']:+.2f}  升降 {c['jz']:+.2f}　"
                         f"末端 ({tcp[0]:.2f}, {tcp[1]:.2f}, {tcp[2]:.2f})"
                         + ("　回原位中" if mm["homing"] else "") + ("　到達邊界" if edge else ""),
                  "clay" if edge else "sage")
    _mm_set_label("cam", f"方位 {mm_cam['azim']:.0f}°　距離 {mm_cam['dist']:.2f} m　仰角 {mm_cam['elev']:.0f}°", "mist")
    state = {"ready": "準備", "playing": "進行中", "over": "結束", "off": "關閉"}[g["state"]]
    secs = int(max(g["time_left"], 0.0) + 0.999)
    _mm_set_label("game", f"{state}　分數 {g['score']}（最高 {g['best']}）　剩 {secs // 60}:{secs % 60:02d}", "sand")


_mm_physics_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(_mm_step)
print("[MM] 手勢遙控已啟動。接著在另一個終端機執行 gesture_controller.py")
