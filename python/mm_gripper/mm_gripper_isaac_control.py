# ============================================================
# mm_gripper 手勢遙控（夾爪版）—— Isaac Sim 端（貼進 Script Editor，或由 launch_mm_gripper.py 執行）
#
# 接收 gesture_controller.py 的 UDP 指令：
#   手臂：右手相對「離合握住那一刻」的位移 hand = (右, 上, 前) -> 末端目標點跟著移動（位置對應）
#         「前」= 遠離遊戲相機、「右」= 畫面右邊，跟著左手轉的視角一起轉（同 mm_class）
#         用 DLS Jacobian IK 追目標點，姿態固定朝下（同 mm_class）
#   夾爪：每一爪 (根部 t2, 末節 t3) 0~1 -> _2 / _3 關節；A_1 / B_1 固定在三指 120° 對稱
#   視角：cam_orbit / cam_zoom -> 遊戲相機 /World/game 環繞 / 放大縮小
# 遊戲：把桌上的物體夾起來放進籃子，鬆手後物體在籃子裡停下來就 +1 分，物體換個位置重新出現。
#
# 安全機制：
#   - 指令中斷超過 MY_WATCHDOG_SEC -> 手臂停住；夾爪「維持最後姿態」（夾著的東西不會掉）
#   - 位移用增量累加（握住那一刻只記錄、不移動），再經過速度上限 MY_MAX_SPEED 才送到目標點：
#     手勢端追蹤跳動 / 封包延遲一次送來一大段，手臂也只會用上限速度平順走過去
#   - 目標點限制在工作空間方塊與可達球內，頂到的那一軸像撞牆一樣停住（手退回來立刻跟上，沒有死區）
#   - 手臂跟不上（被桌子 / 物體擋住、接近奇異姿態）時該方向停止推進並回報「到達邊界」
#
# 前置需求：mm_gripper_setup.py 已經跑過，而且在 Play 狀態。
# ============================================================

import importlib
import json
import math
import os
import socket
import sys
import time

import numpy as np
import omni.physx
import omni.timeline
import omni.ui as ui
import omni.usd
from pxr import Gf, Usd, UsdGeom, Vt

from isaacsim.core.prims import SingleRigidPrim


def _my_code_dir():
    """這個檔案所在的資料夾：launch_mm_gripper.py 執行時有 __file__；貼進 Script Editor 時沒有，
    改用場景檔的位置（mm_demo.usd 在 repo 最外層，程式在 python/mm_gripper/）"""
    f = globals().get("__file__")
    if f and os.path.isfile(f):
        return os.path.dirname(os.path.abspath(f))
    url = omni.usd.get_context().get_stage_url() or ""
    return os.path.join(os.path.dirname(url.replace("file:", "", 1)), "python", "mm_gripper")


if _my_code_dir() not in sys.path:
    sys.path.insert(0, _my_code_dir())
import game_rules as rules  # noqa: E402  遊戲 / 夾取的純邏輯（有單元測試）
import gift_swap  # noqa: E402  掃碼換禮物：換外觀不換物理（有單元測試）
rules = importlib.reload(rules)             # Script Editor 重跑時拿到最新版
gift_swap = importlib.reload(gift_swap)

# ------------------------------------------------------------
# 0. 參數
# ------------------------------------------------------------
MY_BIND_HOST = "0.0.0.0"
MY_CMD_PORT = 50566           # 要跟 mm_protocol.py 的 CMD_PORT 一致
MY_WATCHDOG_SEC = 0.5
MY_TELEM_HZ = 15.0

# ---- 位置跟隨 ----
MY_MAX_SPEED = 0.30           # 目標點最快移動速度 (m/s)：手一次揮很大，手臂也只用這個速度跟過去
MY_FOLLOW_TAU = 0.06          # 目標點追手的時間常數 (s)：再加一層平滑，手抖不會直接傳到手臂
MY_MAX_LEAD = 0.12            # 末端離目標超過這麼遠才把目標拉回（保險）
MY_STALL_LEAD = 0.03          # 末端落後目標超過這麼多 = 跟不上 -> 該方向停止推進、回報「到達邊界」
MY_HOME_SPEED = 0.25
# 靠近減速：張開的指尖離物體 / 桌面 MY_SLOW_FAR 以內、而且還在靠近時，手臂跟手的比例逐漸降到 MY_SLOW_MIN
# （MY_SLOW_NEAR 以內就是最慢）；往外離開時一律全速。快速撞上物體會穿模，最後對準也比較好對
MY_SLOW_NEAR = 0.015
MY_SLOW_FAR = 0.08
MY_SLOW_MIN = 0.4
MY_FINGER_R = 0.075           # 夾爪張開時指尖圍成的圓半徑 (m)

_TABLE_Z = float(MY_TABLE["z"]) if "MY_TABLE" in globals() else 0.12
# 工作空間（TCP）：最低點讓張開的指尖剛好在桌面上方（指尖比 TCP 低約 5 cm）
MY_WS_MIN = np.array([0.25, -0.45, _TABLE_Z + 0.055])
MY_WS_MAX = np.array([0.75, 0.45, 0.70])
MY_REACH_CENTER = np.array([0.0, 0.0, 0.333])   # 肩 (fr3_joint2)
MY_WRIST_OFFSET = np.array([0.0, 0.0, 0.21])    # 腕部中心 - TCP（夾爪朝下）
MY_REACH_RADIUS = 0.78
MY_REACH_MIN_RADIUS = 0.34
MY_LOW_REACH_Z = 0.20
MY_LOW_REACH_RADIUS = 0.75

# ---- IK（同 mm_class）----
MY_EE_CANDIDATES = (("fr3_hand_tcp", np.zeros(3)), ("fr3_hand", np.array([0.0, 0.0, 0.1034])))
MY_KP_POS = 6.0
MY_KP_ROT = 4.0
MY_MAX_LIN_VEL = 0.6
MY_MAX_ANG_VEL = 1.0
MY_DLS_DAMPING = 0.05
MY_NULLSPACE_GAIN = 0.5
MY_MAX_JOINT_LEAD_DEG = 6.0
MY_SET_VELOCITY_TARGETS = True

# ---- 夾爪 ----
# 每一爪：_2 根部 = OPEN -> CLOSE 線性（-45 -> 15，往內收）；
#         _3 末節 = 「跟著根部保持指腹平行」(45 -> 30) + 末段彎曲 t3 * MY_DISTAL_CURL_DEG（往內勾）
#         （實測 headless：_2 / _3 角度變大 = 指尖往夾爪中心收）
# 鍵是封包裡的手指通道（A = 食指、B = 中指、C = 大拇指），值是這根手指控制的夾爪關節。
# 食指控制 B 爪、中指控制 A 爪：從上面看三爪是 C -> B -> A 順時針，人的右手（拇指 -> 食指 -> 中指）也是順時針，
# C 爪轉到左前方之後，B 爪在最遠的位置（食指）、A 爪在右邊（中指），跟相機畫面裡的手一樣。
# 想換回來（食指 = A 爪）就把 "A" / "B" 兩個值對調
MY_JAW_JOINTS = {"A": ("B_2_Joint", "B_3_Joint"), "B": ("A_2_Joint", "A_3_Joint"), "C": ("C_2_Joint", "C_3_Joint")}
# C 爪要朝哪個方向（世界座標繞 z 的角度，度；mm_gripper_setup.py 的 MY_C_JAW_VIEW_DEG 換算來的）。None = 不轉
MY_C_JAW_WORLD_DEG = globals().get("MY_C_JAW_WORLD_DEG")
MY_WRIST_JOINT = "fr3_joint7"
MY_WRIST_LIMIT_MARGIN_DEG = 5.0
MY_DISTAL_CURL_DEG = 35.0         # 太大的話指尖往上翹、離開物體（headless 掃描：60° 時圓柱 / 長條常夾不起來）
MY_ROOT_OVERCLOSE_DEG = 10.0  # 握拳到底時根部再多收幾度（夾小東西 / 夾緊用；仍受關節限位限制）
# A/B 爪固定在三指約 120° 對稱（實測張開時 AB/AC/BC 指尖距離 ≈ 15~16 cm）
#   想改成 A/B 兩指平行對 C：{"A_1_Joint": -90.0, "B_1_Joint": 90.0}（實測 AB 指尖相距 1.3 cm）
MY_SPREAD_FIXED = {"A_1_Joint": -30.0, "B_1_Joint": 30.0}
MY_GRIP_SPEED_DEG = 240.0     # 夾爪關節目標最快變化速度 (°/s)
MY_SPREAD_SPEED_DEG = 120.0
# 接觸限壓：送出去的關節目標最多領先實際角度這麼多度。手指碰到物體停住後，就算手握到底，
# 夾持力也只有 stiffness × 這個角度（不限的話位置誤差幾十度 -> 力量過大 + 手指震盪，物體會被擠飛）
MY_GRIP_MAX_LEAD_DEG = 15.0   # 原本 10°：物體放大放輕後加一點夾持力
# mm_demo.usd 夾爪驅動的阻尼幾乎是 0（0.0001 Nm·s/°），閉合會震盪；執行時把阻尼調成 stiffness × 這個比例
# （只改 physics view，不改場景檔）。None = 不調整
MY_GRIP_DAMPING_RATIO = 0.05

# ---- 夾取輔助 ----
# 純物理夾取對手勢操作來說太嚴格（要對很準、閉合時容易把物體擠飛），這個專案是給小朋友玩的，所以：
#   套住就夾住：手握起來（食指 + 中指實際彎曲度，手勢端送的 grasp >= MY_ASSIST_CLOSE）而且夾爪套在物體上，立刻夾住；
#     沒有時間限制。grasp 不套夾爪曲線：曲線調到 2.0 時三爪指令 = 彎曲度的平方，原本用指令判斷要彎到約 59% 才夾，
#     手半握時夾爪看起來合起來了卻沒夾住（「很滑」）。舊版手勢端沒有 grasp 時退回用三爪根部指令平均
#   有點黏：手要張開到 80% 才放下（grasp < MY_ASSIST_RELEASE = 0.20），握得不夠緊、手指抖一下都不會掉
#   不能懸空夾：指尖要比物體頂面低 MY_ASSIST_MIN_OVERLAP 以上（夾爪真的套在物體上）才算；夾住之後物體要能
#              進到三指中間，進不來（被手指擋在外面）就放掉，手張開過才能再夾一次
# 手指仍然照常閉合、碰到物體（看起來是夾住的）。
# 做法是「有彈性的磁鐵」：每一步給物體一個朝目標位置（三指正中間、頂面在手指近端下方）的速度，
# 而不是直接瞬移。物體只有 50 g，碰到手指 / 桌面會被擋住、自己讓開；若硬性瞬移，物體只要跟夾爪零件
# 有一點重疊，物理引擎每一幀都會用很大的力推開，力全部落在手臂上，手臂越推越遠（headless 實測）
MY_GRASP_ASSIST = True
MY_ASSIST_CLOSE = 0.35        # 三爪根部命令平均 >= 這個值 = 夾
MY_ASSIST_RELEASE = 0.20      # < 這個值 = 放開（手張開到 80%）
MY_ASSIST_CENTER_SEC = 0.1    # 拉到三指中間的時間常數
MY_ASSIST_TAU = 0.05          # 物體追目標位置的時間常數 (s)，越小越「黏」
MY_ASSIST_HANG = 0.02         # 物體頂面至少在 TCP 下方多少（手指近端連桿最低到 TCP 下方 1.6 cm）
MY_ASSIST_TIP_BELOW = 0.05    # 張開的指尖在 TCP 下方多少 (m)
# 指尖至少要比物體頂面低這麼多才能夾 (m)。原本物體中心在 TCP 下方 20 cm 內都算，夾爪懸在物體上方握拳，
# 物體就吊在夾爪下面被帶走（懸空夾）
MY_ASSIST_MIN_OVERLAP = 0.02
MY_ASSIST_SETTLE_SEC = 0.8    # 夾住後給物體這麼久的時間滑進三指中間
MY_ASSIST_HELD_TOL = 0.065    # 之後物體離三指中間超過這麼遠 = 沒有真的夾在手指中間 -> 放掉
# （原本 0.045：偏 5 cm、手半握就抬起來時，物體還沒滑進中間就被放掉。headless 偏 0~6 cm × 半握 / 全握：28/30 -> 30/30）
# 物體被卡住、離目標超過這麼遠就放開。要比 MY_ASSIST_RADIUS 大：物體在邊緣被夾住時常被手指擋著進不到正中間，
# 原本 0.08 < 半徑 0.09，偏 8 cm 時會「夾住 -> 馬上掉」反覆好幾次（headless 實測）
MY_ASSIST_LOST = 0.15
# 夾住期間手指只要輕輕碰到物體：物體已經由輔助固定，不需要夾持力。若照樣用 MY_GRIP_MAX_LEAD_DEG 擠，
# 三指的力只要不平衡（沒對準時一定不平衡），力量會透過「被固定的物體」直接推到手臂上，手臂越推越遠
# （headless 實測：偏 2 cm 時 C 爪一直推，手臂往 -x 漂 12 cm）
MY_ASSIST_GRIP_LEAD_DEG = 6.0
# 物體中心離 TCP 正下方軸線的水平距離上限 (m)：夾爪張開時指尖圍成約 15 cm 的圓。
# 越大越容易夾到（0.11 = 偏 10 cm 也夾得到；0.09 = 要對到 8 cm 以內，稍微有點難度）
MY_ASSIST_RADIUS = 0.09
MY_ASSIST_ABOVE_MAX = 0.03    # 物體中心最多可以比 TCP 高多少 (m)
MY_ASSIST_HINT_HEIGHT = 0.20  # 指尖在物體頂面上方這個高度內、還不夠低 -> 提示「再往下」

# 手勢端「專業模式」可以即時調整的參數：名稱 -> (全域變數, 下限, 上限)。封包裡的 params 會套用到這些變數，
# 目前的值隨遙測回報（mm_gripper/tuning.py 是手勢端的對照表）
MY_TUNABLE = {
    "assist_radius": ("MY_ASSIST_RADIUS", 0.03, 0.20),
    "assist_overlap": ("MY_ASSIST_MIN_OVERLAP", 0.0, 0.06),
    "assist_close": ("MY_ASSIST_CLOSE", 0.15, 0.95),
    "max_speed": ("MY_MAX_SPEED", 0.05, 0.80),
}
MY_PARAM_DEFAULTS = {_k: float(globals()[_v[0]]) for _k, _v in MY_TUNABLE.items()}

# ---- 遊戲 ----
MY_GAME_ENABLED = True
MY_GOAL_SETTLE_SEC = 0.5      # 物體在籃子裡靜止多久算得分（歪靠在牆上、疊在別的物體上都算）
MY_REST_SPEED = 0.05          # 小於這個速度 (m/s) 算靜止
MY_HELD_LIFT = 0.02           # 物體離桌面超過這麼高、又在 TCP 附近 = 夾著
MY_HELD_DIST = 0.18
MY_SPAWN_MIN = np.array([0.36, -0.12])   # 重新出現的範圍（會避開籃子）
MY_SPAWN_MAX = np.array([0.62, 0.32])

MY_SHOW_TARGET_MARKER = False  # 目標點小球（夾爪中間那顆）：小朋友版不顯示
MY_SHOW_DROP_RING = True       # 夾爪正下方的落點圓圈：灰 = 還不能夾、綠 = 物體在夾爪範圍內，握拳就能夾
MY_RING_COLOR_IDLE = (0.55, 0.53, 0.50)
MY_RING_COLOR_READY = (0.45, 0.80, 0.45)
# 物體外框：夾爪對準（可以夾，落點圓圈變綠）的物體 = 綠框、夾著的物體 = 琥珀色框（RGBA）。
# 白框試過：夾爪是白色、畫面偏亮，headless 截圖幾乎看不到
# 外框粗細是 Isaac 的全域設定 /persistent/app/viewport/outline/width（預設 2 像素；會存進 Isaac 的使用者設定，
# 平常選取物件的外框也會跟著變，所以這裡不改）
MY_SHOW_OUTLINE = True
MY_OUTLINE_READY = (0.45, 0.80, 0.45, 1.0)
MY_OUTLINE_HELD = (1.0, 0.62, 0.05, 1.0)
MY_SHOW_WORKSPACE = True
MY_MARKER_ROOT = "/World/mm_gripper/markers"

# ---- 掃碼換禮物（gift_server.py + gesture_controller.py 送來的 gift 指令）----
# 小朋友用手機拍的禮物經 TRELLIS 變成 3D 模型，換掉方塊 / 圓柱 / 長條的「外觀」：原本的碰撞體、質量、尺寸、
# 摩擦全部不動（只把原本的 prim 設成 invisible，另外放一個純顯示的 Mesh 每一步跟著剛體的位置走），
# 所以夾起來的手感跟原本一模一樣。復原 = 拿掉我們加的 session sublayer。下載下來的貼圖暫存在這裡：
MY_GIFT_CACHE = os.path.expanduser("~/.cache/mm_gripper/gifts")

# ---- 環繞視角（同 mm_class）----
MY_GAME_CAMERA_PATH = "/World/game"
MY_ORBIT_CENTER = None                 # None = 桌面中心上方
MY_ORBIT_AZIM_DEG = float(globals().get("MY_VIEW_AZIM_DEG", 0.0))   # 夾爪方向是照這個視角轉的（mm_gripper_setup.py）
MY_ORBIT_ELEV_DEG = 15.0               # 接近平視（只稍微往下看）；想看清楚前後可以用左手比食指轉視角
MY_ORBIT_DIST = 1.6
MY_ORBIT_DIST_RANGE = (0.8, 3.0)
MY_ORBIT_SPEED_DEG = 75.0
MY_ORBIT_INVERT = False
MY_ZOOM_SPEED = 0.9
MY_ORBIT_SMOOTH_SEC = 0.12
MY_GAME_CAMERA_FOCAL = 18.0
MY_USE_GAME_CAMERA = True

# ------------------------------------------------------------
# 1. 清掉舊的 callback / socket / 視窗
# ------------------------------------------------------------
for _n in ("_my_physics_sub", "_mm_physics_sub", "_ik_physics_sub", "_auto_physics_sub", "_fr3_physics_sub"):
    _sub = globals().get(_n)
    if _sub is not None:
        try:
            _sub.unsubscribe()
        except Exception:
            pass
        if _n != "_my_physics_sub":
            print(f"[MY] 停掉 {_n}（其他控制腳本會跟手勢控制搶關節目標）")
    globals()[_n] = None

for _n in ("_my_sock", "_mm_sock"):
    if globals().get(_n) is not None:
        try:
            globals()[_n].close()
        except Exception:
            pass
        globals()[_n] = None

if globals().get("my_window") is not None:
    try:
        my_window.visible = False
        my_window.destroy()
    except Exception:
        pass
    my_window = None

_missing = [n for n in ("robot", "ARM_JOINT_NAMES", "ARM_JOINT_LIMITS_DEG", "OPEN_POSITION", "CLOSE_POSITION",
                        "GRIPPER_JOINT_LIMITS_DEG", "MY_OBJECTS", "my_objects_view") if n not in globals()]
if _missing:
    raise RuntimeError(f"[MY] 找不到 {_missing}，請先執行 mm_gripper_setup.py")
if not omni.timeline.get_timeline_interface().is_playing():
    print("[MY] ⚠️ 模擬不是 Play 狀態，按下 ▶ Play 之後控制才會開始")

_my_stage = omni.usd.get_context().get_stage()


# ------------------------------------------------------------
# 2. 小工具
# ------------------------------------------------------------
def _my_quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _my_quat_to_rotmat(q):
    w, x, y, z = np.asarray(q, dtype=float) / (np.linalg.norm(q) + 1e-12)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _my_rot_error(q_target, q_current):
    w, x, y, z = q_current
    q_err = _my_quat_mul(q_target, np.array([w, -x, -y, -z]))
    if q_err[0] < 0:
        q_err = -q_err
    return 2.0 * q_err[1:4]


def _my_skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


# ------------------------------------------------------------
# 3. 手臂 / 夾爪索引
# ------------------------------------------------------------
_my_arm_idx = np.array([robot.dof_names.index(n) for n in ARM_JOINT_NAMES])
_my_lim = np.deg2rad(np.array([ARM_JOINT_LIMITS_DEG[n] for n in ARM_JOINT_NAMES]))

_my_body_names = list(getattr(robot, "body_names", []) or [])
_my_robot_root = globals().get("ROBOT_PRIM_PATH", "/World/fr3")
_my_ee_name, _my_ee_offset = next(((n, off) for n, off in MY_EE_CANDIDATES if n in _my_body_names), (None, None))
if _my_ee_name is None:
    raise RuntimeError(f"[MY] body_names 裡找不到 {[n for n, _ in MY_EE_CANDIDATES]}: {_my_body_names}")
_my_jac_idx = max(_my_body_names.index(_my_ee_name) - 1, 0)
_my_ee_paths = [str(p.GetPath()) for p in _my_stage.Traverse()
                if p.GetName() == _my_ee_name and str(p.GetPath()).startswith(_my_robot_root)]
if not _my_ee_paths:
    raise RuntimeError(f"[MY] 場景裡找不到 {_my_ee_name}")
_my_ee = SingleRigidPrim(prim_path=_my_ee_paths[0])


def _my_link(name):
    paths = [str(p.GetPath()) for p in _my_stage.Traverse()
             if p.GetName() == name and str(p.GetPath()).startswith(_my_robot_root)]
    return SingleRigidPrim(prim_path=paths[0]) if paths else None


_my_jaw_links = (_my_link("A_3_Link"), _my_link("B_3_Link"))        # 量 C 爪方向用（C 在 A、B 中間的正對面）

_my_grip_names = [n for js in MY_JAW_JOINTS.values() for n in js] + list(MY_SPREAD_FIXED)
_my_grip_names = [n for n in _my_grip_names if n in robot.dof_names]
_my_grip_idx = np.array([robot.dof_names.index(n) for n in _my_grip_names])
_my_grip_lim = {n: GRIPPER_JOINT_LIMITS_DEG.get(n, (-180.0, 180.0)) for n in _my_grip_names}
print(f"[MY] 控制點 {_my_ee_paths[0]}，夾爪關節 {_my_grip_names}")


def _my_read_tcp():
    pos, rot = _my_ee.get_world_pose()
    pos, rot = np.asarray(pos, dtype=float), np.asarray(rot, dtype=float)
    r_off = _my_quat_to_rotmat(rot) @ _my_ee_offset
    return pos + r_off, rot, r_off


def _my_c_jaw_world_deg():
    """C 爪現在朝哪個方向（世界座標繞 z，度）：A、B 兩爪末節中點的反方向。量不到回傳 None"""
    if any(link is None for link in _my_jaw_links):
        return None
    tcp = _my_read_tcp()[0]
    d = -sum(np.asarray(link.get_world_pose()[0], dtype=float) - tcp for link in _my_jaw_links)
    return None if np.hypot(d[0], d[1]) < 1e-4 else math.degrees(math.atan2(d[1], d[0]))


def _my_orient_wrist():
    """轉第七軸，讓 C 爪朝 MY_C_JAW_WORLD_DEG。有轉動回傳 True（要等下一個 physics step 姿態才會更新）"""
    if MY_C_JAW_WORLD_DEG is None or my.get("wrist_done") or MY_WRIST_JOINT not in robot.dof_names:
        return False
    cur = _my_c_jaw_world_deg()
    jac = robot.get_jacobians()
    if cur is None or jac is None:
        my["wrist_done"] = True
        return False
    err = (MY_C_JAW_WORLD_DEG - cur + 180.0) % 360.0 - 180.0
    tries = my.get("wrist_tries", 0)
    if abs(err) < 1.0 or tries >= 3:
        my["wrist_done"] = True
        print(f"[MY] 夾爪方向：C 爪朝世界 {cur:.0f}°（目標 {MY_C_JAW_WORLD_DEG:.0f}°）")
        return False
    jac = np.asarray(jac)
    k = ARM_JOINT_NAMES.index(MY_WRIST_JOINT)
    yaw_per_rad = float((jac[0, _my_jac_idx] if jac.ndim == 4 else jac[_my_jac_idx])[5, _my_arm_idx[k]])
    if abs(yaw_per_rad) < 0.5:                      # 第七軸不是垂直的（夾爪沒有朝下）：不處理
        my["wrist_done"] = True
        return False
    q = np.asarray(robot.get_joint_positions(), dtype=np.float32).reshape(1, -1).copy()
    i = robot.dof_names.index(MY_WRIST_JOINT)
    lo, hi = np.deg2rad(ARM_JOINT_LIMITS_DEG[MY_WRIST_JOINT]) + np.deg2rad(MY_WRIST_LIMIT_MARGIN_DEG) * np.array([1, -1])
    want = float(q[0, i]) + math.radians(err) / yaw_per_rad
    cands = [c for c in (want, want + 2 * math.pi, want - 2 * math.pi) if lo <= c <= hi]
    if not cands:
        my["wrist_done"] = True
        print(f"[MY] ⚠️ 第七軸轉到 {math.degrees(want):.0f}° 才能讓 C 爪朝 {MY_C_JAW_WORLD_DEG:.0f}°，超出限位，維持原本的方向")
        return False
    q[0, i] = min(cands, key=lambda c: abs(c - float(q[0, i])))
    zeros = np.zeros_like(q)
    robot.set_joint_positions(q)
    robot.set_joint_velocities(zeros)
    robot.set_joint_position_targets(q)
    robot.set_joint_velocity_targets(zeros)
    my["wrist_tries"] = tries + 1
    print(f"[MY] 第七軸轉到 {math.degrees(float(q[0, i])):.0f}°（C 爪 {cur:.0f}° -> {MY_C_JAW_WORLD_DEG:.0f}°）")
    return True


def _my_reach_dist(p):
    return float(np.linalg.norm(p + MY_WRIST_OFFSET - MY_REACH_CENTER))


def _my_reach_limit(p):
    if p[2] >= MY_LOW_REACH_Z:
        return MY_REACH_RADIUS
    t = min((MY_LOW_REACH_Z - p[2]) / max(MY_LOW_REACH_Z - MY_WS_MIN[2], 1e-6), 1.0)
    return MY_REACH_RADIUS - t * (MY_REACH_RADIUS - MY_LOW_REACH_RADIUS)


def _my_move_target(p, delta):
    """逐軸移動目標點；超出方塊或往可達球外推的那一軸就停住（像撞牆）。回傳 (新位置, 各軸是否被擋)"""
    q = p.copy()
    hit = np.zeros(3, dtype=bool)
    for i in np.argsort(-np.abs(delta)):
        if delta[i] == 0.0:
            continue
        cand = q.copy()
        cand[i] = np.clip(cand[i] + delta[i], MY_WS_MIN[i], MY_WS_MAX[i])
        if cand[i] != q[i] + delta[i]:
            hit[i] = True
        d_new, d_old = _my_reach_dist(cand), _my_reach_dist(q)
        over_new, over_old = d_new - _my_reach_limit(cand), d_old - _my_reach_limit(q)
        if (over_new > 0 and over_new > over_old) or (d_new < MY_REACH_MIN_RADIUS and d_new < d_old):
            hit[i] = True
            continue
        q = cand
    return q, hit


def _my_clamp_workspace(p):
    q = np.clip(p, MY_WS_MIN, MY_WS_MAX)
    d = q + MY_WRIST_OFFSET - MY_REACH_CENTER
    n = np.linalg.norm(d)
    if n > MY_REACH_RADIUS:
        q = MY_REACH_CENTER + d / n * MY_REACH_RADIUS - MY_WRIST_OFFSET
    return q


my = {
    "q_cmd": None, "q_home": None, "home_tcp": None,
    "target_pos": None, "target_rot": None,
    "pending": np.zeros(3),        # 手已經移動、手臂還沒走完的位移（世界座標）
    "last_hand": None,             # 上一個封包的 hand（同一次離合內做差分）
    "clutch_id": None,
    "limit": np.zeros(3, dtype=bool),
    "cmd": {"clutch": False, "clutch_id": 0, "hand": [0.0, 0.0, 0.0], "grip": None,
            "cam_orbit": 0.0, "cam_zoom": 0.0, "paused": False},
    "cmd_t": -1e9, "cmd_count": 0, "peer": None, "sid": None, "last_event_id": None,
    "homing": False, "enabled": True, "telem_t": 0.0,
    # 夾爪：手勢給的 (t2, t3)，以及目前送出去的關節目標（度，經過速度限制）
    "grip_cmd": {j: np.zeros(2) for j in MY_JAW_JOINTS},
    "grasp_cmd": None,             # 手勢端送的 grasp（手握多緊，不套夾爪曲線）；None = 舊版手勢端，用 grip_cmd 判斷
    "grip_target": {n: float(OPEN_POSITION.get(n, 0.0)) for n in _my_grip_names},
    # 夾取輔助：attached = (物體索引, 在 TCP 座標下的相對位置, 相對姿態, 上一步 TCP 位置) 或 None
    #           armed = 手指張開過才能再夾（避免握著拳把手伸過去就直接吸住）
    #           assist_block = 剛剛沒夾好被放掉：手張開過才能再夾
    "attached": None, "grab_ready": None, "grab_above": None, "assist_block": False, "attach_age": 0.0,
    "slow": 1.0,                   # 靠近減速：這一步手臂跟手的比例（1 = 沒有減速）
    "attach_z": 0.0,
    "game": {"state": "off", "score": 0, "elapsed": 0.0, "started": False, "held": None,
             "settle": {}, "fallen": {}},
}
_my_rng = np.random.default_rng()


# ------------------------------------------------------------
# 4. 場景標記（session layer，純視覺）
# ------------------------------------------------------------
def _my_set_pos(prim, p):
    if prim is not None:
        with Usd.EditContext(_my_stage, _my_stage.GetSessionLayer()):
            UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(*[float(v) for v in p]))


def _my_build_markers():
    with Usd.EditContext(_my_stage, _my_stage.GetSessionLayer()):
        UsdGeom.Xform.Define(_my_stage, MY_MARKER_ROOT)
        sp = UsdGeom.Sphere.Define(_my_stage, f"{MY_MARKER_ROOT}/target")
        sp.CreateRadiusAttr(0.010)
        sp.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.655, 0.710, 0.612)]))
        sp.CreateDisplayOpacityAttr(Vt.FloatArray([0.85]))
        UsdGeom.XformCommonAPI(sp.GetPrim()).SetTranslate(Gf.Vec3d(0, 0, -10))
        img = UsdGeom.Imageable(sp.GetPrim())
        img.MakeVisible() if MY_SHOW_TARGET_MARKER else img.MakeInvisible()
        curves = UsdGeom.BasisCurves.Define(_my_stage, f"{MY_MARKER_ROOT}/workspace")
        if MY_SHOW_WORKSPACE:
            lo, hi = MY_WS_MIN, MY_WS_MAX
            c = [np.array([x, y, z]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
            edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
            curves.CreateTypeAttr(UsdGeom.Tokens.linear)
            curves.CreateCurveVertexCountsAttr(Vt.IntArray([2] * len(edges)))
            curves.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, c[i])) for e in edges for i in e]))
            curves.CreateWidthsAttr(Vt.FloatArray([0.002]))
            curves.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            curves.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.580, 0.663, 0.722)]))
        else:
            UsdGeom.Imageable(curves.GetPrim()).MakeInvisible()
        ring = UsdGeom.Cylinder.Define(_my_stage, f"{MY_MARKER_ROOT}/drop_ring")
        ring.CreateRadiusAttr(0.045)
        ring.CreateHeightAttr(0.002)
        ring.CreateAxisAttr(UsdGeom.Tokens.z)
        ring.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*MY_RING_COLOR_IDLE)]))
        ring.CreateDisplayOpacityAttr(Vt.FloatArray([0.9]))
        UsdGeom.XformCommonAPI(ring.GetPrim()).SetTranslate(Gf.Vec3d(0, 0, -10))
        rimg = UsdGeom.Imageable(ring.GetPrim())
        rimg.MakeVisible() if MY_SHOW_DROP_RING else rimg.MakeInvisible()
        return (sp.GetPrim() if MY_SHOW_TARGET_MARKER else None), (ring if MY_SHOW_DROP_RING else None)


_my_target_prim, _my_ring = _my_build_markers()
_my_ring_ready = None
_my_gifts = gift_swap.GiftSwapper(gift_swap.UsdGiftBackend(_my_stage, MY_OBJECTS, MY_GIFT_CACHE), MY_OBJECTS,
                                  MY_GIFT_CACHE)
my["gifts"] = {}                         # 物體名稱 -> 換上的禮物名稱（isaac_dashboard.py 顯示用）


def _my_sync_gift_labels():
    """my["gifts"]（物體名稱 -> 禮物名稱）跟著換模型的狀態走：遙測、螢幕 1 的標籤、面板都讀這個"""
    my["gifts"] = {name: info["label"] for name, info in _my_gifts.state()["gifts"].items()}


def my_restore_gifts():
    """把所有換過外觀的物體換回原本的樣子（面板按鈕 / 手勢端 U 鍵 / 手機頁面都走這裡）"""
    _my_gifts.restore()
    _my_sync_gift_labels()


def _my_update_ring(tcp):
    """落點圓圈放在夾爪正下方的桌面（或地面）上，物體在夾爪範圍內就變綠色"""
    global _my_ring_ready
    if _my_ring is None:
        return
    on_table = bool(np.all(tcp[:2] >= MY_TABLE["min"][:2]) and np.all(tcp[:2] <= MY_TABLE["max"][:2]))
    _my_set_pos(_my_ring.GetPrim(), (tcp[0], tcp[1], (_TABLE_Z if on_table else 0.0) + 0.0015))
    ready = my["grab_ready"] is not None or my["attached"] is not None
    if ready != _my_ring_ready:
        _my_ring_ready = ready
        with Usd.EditContext(_my_stage, _my_stage.GetSessionLayer()):
            _my_ring.GetDisplayColorAttr().Set(
                Vt.Vec3fArray([Gf.Vec3f(*(MY_RING_COLOR_READY if ready else MY_RING_COLOR_IDLE))]))


# ------------------------------------------------------------
# 5. 環繞視角
# ------------------------------------------------------------
def _my_orbit_center():
    if MY_ORBIT_CENTER is not None:
        return np.asarray(MY_ORBIT_CENTER, float)
    c = (MY_TABLE["min"] + MY_TABLE["max"]) / 2.0
    return np.array([c[0], c[1], _TABLE_Z + 0.12])


my_cam = {"azim": MY_ORBIT_AZIM_DEG, "elev": MY_ORBIT_ELEV_DEG, "dist": MY_ORBIT_DIST,
          "orbit_v": 0.0, "zoom_v": 0.0, "op": None}


def _my_camera_eye():
    az, el = math.radians(my_cam["azim"]), math.radians(my_cam["elev"])
    return _my_orbit_center() + my_cam["dist"] * np.array(
        [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def _my_control_axes():
    """(前 = 遠離鏡頭的水平方向, 右 = 畫面右邊)，跟著方位角轉"""
    az = math.radians(my_cam["azim"])
    return np.array([-math.cos(az), -math.sin(az), 0.0]), np.array([-math.sin(az), math.cos(az), 0.0])


def _my_apply_camera():
    if my_cam["op"] is None:
        return
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, _my_camera_eye())), Gf.Vec3d(*map(float, _my_orbit_center())),
                                   Gf.Vec3d(0.0, 0.0, 1.0))
    with Usd.EditContext(_my_stage, _my_stage.GetSessionLayer()):
        my_cam["op"].Set(view.GetInverse())


def _my_build_game_camera():
    with Usd.EditContext(_my_stage, _my_stage.GetSessionLayer()):
        cam = UsdGeom.Camera.Define(_my_stage, MY_GAME_CAMERA_PATH)
        cam.GetFocalLengthAttr().Set(MY_GAME_CAMERA_FOCAL)
        cam.GetHorizontalApertureAttr().Set(20.955)
        cam.GetVerticalApertureAttr().Set(20.955 * 9.0 / 16.0)
        cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 100.0))
        xf = UsdGeom.Xformable(cam.GetPrim())
        xf.ClearXformOpOrder()
        my_cam["op"] = xf.AddTransformOp(opSuffix="myOrbit")
    _my_apply_camera()
    if MY_USE_GAME_CAMERA:
        try:
            from omni.kit.viewport.utility import get_active_viewport
            vp = get_active_viewport()
            if vp is not None:
                vp.camera_path = MY_GAME_CAMERA_PATH
        except Exception as e:
            print(f"[MY] 切換 Viewport 相機失敗（{e}），可從 Viewport 左上的相機選單手動選 game")


def my_reset_camera():
    my_cam.update(azim=MY_ORBIT_AZIM_DEG, elev=MY_ORBIT_ELEV_DEG, dist=MY_ORBIT_DIST, orbit_v=0.0, zoom_v=0.0)
    _my_apply_camera()
    print("[MY] 視角重設")


def _my_camera_step(dt, orbit_cmd, zoom_cmd):
    a = 1.0 - math.exp(-dt / max(MY_ORBIT_SMOOTH_SEC, 1e-3))
    sign = -1.0 if MY_ORBIT_INVERT else 1.0
    my_cam["orbit_v"] += a * (sign * orbit_cmd * MY_ORBIT_SPEED_DEG - my_cam["orbit_v"])
    my_cam["zoom_v"] += a * (zoom_cmd * MY_ZOOM_SPEED - my_cam["zoom_v"])
    if abs(my_cam["orbit_v"]) < 0.05 and abs(my_cam["zoom_v"]) < 1e-3:
        my_cam["orbit_v"] = my_cam["zoom_v"] = 0.0
        return
    my_cam["azim"] = (my_cam["azim"] + my_cam["orbit_v"] * dt) % 360.0
    lo, hi = MY_ORBIT_DIST_RANGE
    my_cam["dist"] = float(np.clip(my_cam["dist"] * math.exp(-my_cam["zoom_v"] * dt), lo, hi))
    _my_apply_camera()


_my_build_game_camera()


# ------------------------------------------------------------
# 6. 夾爪
# ------------------------------------------------------------
def _my_jaw_targets(jaw, t2, t3):
    n2, n3 = MY_JAW_JOINTS[jaw]
    o2, c2 = OPEN_POSITION[n2], CLOSE_POSITION[n2]
    o3, c3 = OPEN_POSITION[n3], CLOSE_POSITION[n3]
    root = o2 + (c2 - o2) * t2 + MY_ROOT_OVERCLOSE_DEG * max(t2 - 0.9, 0.0) / 0.1
    distal = o3 + (c3 - o3) * t2 + MY_DISTAL_CURL_DEG * t3
    return {n2: root, n3: distal}


def _my_desired_gripper():
    out = {}
    for jaw, (t2, t3) in my["grip_cmd"].items():
        out.update(_my_jaw_targets(jaw, float(np.clip(t2, 0, 1)), float(np.clip(t3, 0, 1))))
    out.update(MY_SPREAD_FIXED)
    return {n: float(np.clip(v, *_my_grip_lim[n])) for n, v in out.items() if n in _my_grip_lim}


def _my_tune_gripper_damping():
    if MY_GRIP_DAMPING_RATIO is None:
        return
    try:
        kps, kds = robot.get_gains(joint_indices=_my_grip_idx)
        kps = np.asarray(kps, dtype=float).reshape(1, -1)
        new_kds = np.maximum(np.asarray(kds, dtype=float).reshape(1, -1), kps * MY_GRIP_DAMPING_RATIO)
        robot.set_gains(kps=kps, kds=new_kds, joint_indices=_my_grip_idx)
        print(f"[MY] 夾爪阻尼 -> stiffness × {MY_GRIP_DAMPING_RATIO}（避免閉合時震盪）")
    except Exception as e:
        print(f"[MY] 調整夾爪阻尼失敗（{e}），維持場景設定")


def _my_gripper_step(dt):
    desired = _my_desired_gripper()
    for n, v in desired.items():
        cur = my["grip_target"][n]
        rate = MY_SPREAD_SPEED_DEG if n in MY_SPREAD_FIXED else MY_GRIP_SPEED_DEG
        my["grip_target"][n] = cur + float(np.clip(v - cur, -rate * dt, rate * dt))
    sent = np.array([my["grip_target"][n] for n in _my_grip_names])
    lead = MY_ASSIST_GRIP_LEAD_DEG if my["attached"] is not None else MY_GRIP_MAX_LEAD_DEG
    if lead is not None:
        q = robot.get_joint_positions(joint_indices=_my_grip_idx)
        if q is not None:
            q = np.rad2deg(np.asarray(q, dtype=float).reshape(-1))
            sent = np.clip(sent, q - lead, q + lead)
    robot.set_joint_position_targets(np.deg2rad(sent).astype(np.float32), joint_indices=_my_grip_idx)


def _my_measured_gripper():
    """回傳 {jaw: 根部實際彎曲 0~1}"""
    q = robot.get_joint_positions(joint_indices=_my_grip_idx)
    if q is None:
        return {}
    q = dict(zip(_my_grip_names, np.rad2deg(np.asarray(q, dtype=float).reshape(-1))))
    meas = {}
    for jaw, (n2, _) in MY_JAW_JOINTS.items():
        if n2 in q:
            meas[jaw] = round(float(np.clip((q[n2] - OPEN_POSITION[n2]) / (CLOSE_POSITION[n2] - OPEN_POSITION[n2]), 0, 1.2)), 3)
    return meas


def my_open_gripper():
    """手勢端沒連線 / 暫停時用（連線中下一個封包又會跟著手指）"""
    for j in my["grip_cmd"]:
        my["grip_cmd"][j] = np.zeros(2)
    print("[MY] 夾爪張開")


# ------------------------------------------------------------
# 6.5 夾取輔助（MY_GRASP_ASSIST）
# ------------------------------------------------------------
def _my_quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _my_detach(reason=""):
    att = my["attached"]
    if att is None:
        return
    my_objects_view.set_velocities(np.zeros((1, 6)), indices=np.array([att[0]]))
    my["attached"] = None
    print(f"[MY] 放下 {MY_OBJECTS[att[0]]['name']}" + (f"（{reason}）" if reason else ""))


def _my_object_top(i, p, quat):
    """物體頂面的高度（世界 z）：照目前的姿態算，倒下來也對"""
    half = np.asarray(MY_OBJECTS[i]["size"], dtype=float) / 2.0
    return float(p[2] + np.abs(_my_quat_to_rotmat(quat)[2]) @ half)


def _my_grasp_assist(dt, tcp, rot):
    """三爪合到 MY_ASSIST_CLOSE 時，套在夾爪裡的物體固定跟著 TCP 走；張開到 MY_ASSIST_RELEASE 以下放下"""
    if not MY_GRASP_ASSIST:
        return
    close = my["grasp_cmd"]
    if close is None:
        close = float(np.mean([my["grip_cmd"][j][0] for j in my["grip_cmd"]]))
    release = min(MY_ASSIST_RELEASE, MY_ASSIST_CLOSE - 0.05)
    if close < release:
        my["assist_block"] = False                          # 手張開過了，可以再夾
    att = my["attached"]
    if att is None:
        # 夾爪範圍內最近的物體（不管有沒有在夾，落點圓圈 / HUD 用來提示「可以夾了」）
        pos, quat = my_objects_view.get_world_poses()
        pos = np.asarray(pos, dtype=float).reshape(-1, 3)
        quat = np.asarray(quat, dtype=float).reshape(-1, 4)
        tip_z = tcp[2] - MY_ASSIST_TIP_BELOW
        best, best_h, above, above_h = None, MY_ASSIST_RADIUS, None, MY_ASSIST_RADIUS
        for i, p in enumerate(pos):
            h = float(np.linalg.norm(p[:2] - tcp[:2]))
            if h >= MY_ASSIST_RADIUS or p[2] - tcp[2] > MY_ASSIST_ABOVE_MAX:
                continue
            gap = tip_z - _my_object_top(i, p, quat[i])      # 指尖比物體頂面高多少（負的 = 已經套下去）
            if gap <= -MY_ASSIST_MIN_OVERLAP:
                if h < best_h:
                    best, best_h = i, h
            elif gap <= MY_ASSIST_HINT_HEIGHT and h < above_h:
                above, above_h = i, h                        # 對準了但還懸在上面：不能夾，提示再往下
        my["grab_ready"] = best
        my["grab_above"] = above if best is None else None
        if best is None or close < MY_ASSIST_CLOSE or my["assist_block"]:
            return
        R = _my_quat_to_rotmat(rot)
        my["attached"] = (best, R.T @ (pos[best] - tcp), _my_quat_mul(_my_quat_conj(rot), quat[best]), tcp.copy())
        my["grab_ready"], my["grab_above"], my["attach_age"], my["attach_z"] = None, None, 0.0, float(tcp[2])
        print(f"[MY] 夾住 {MY_OBJECTS[best]['name']}（偏離中心 {best_h * 100:.1f} cm）")
        return
    if close < release:                                    # 張開到 80% 才放下
        _my_detach("夾爪張開")
        return
    i, rel_p, rel_q, last_tcp = att
    my["attach_age"] += dt
    rel_p = rel_p.copy()
    k = math.exp(-dt / max(MY_ASSIST_CENTER_SEC, 1e-3))
    rel_p[:2] *= k                                         # TCP 座標的 x / y = 垂直夾爪軸 -> 拉到正中間
    hang = MY_OBJECTS[i]["size"][2] / 2 + MY_ASSIST_HANG   # TCP 座標的 z = 往下
    if rel_p[2] > hang:                                    # 物體比手指低：拉上來。比較高就維持原位
        rel_p[2] = hang + (rel_p[2] - hang) * k            # （往下壓的話物體被壓在桌上，摩擦力讓它滑不進中間）
    R = _my_quat_to_rotmat(rot)
    target = tcp + R @ rel_p
    pos, quat = my_objects_view.get_world_poses(indices=np.array([i]))
    p, q = np.asarray(pos, dtype=float).reshape(3), np.asarray(quat, dtype=float).reshape(4)
    settled = my["attach_age"] > MY_ASSIST_SETTLE_SEC
    # 還沒滑進三指中間就把手臂抬起來：不等了，直接放掉（不然物體會貼在夾爪外面被帶到半空中）
    lifting = tcp[2] - my["attach_z"] > 0.015 and np.linalg.norm((R.T @ (p - tcp))[:2]) > MY_ASSIST_HELD_TOL
    if lifting or np.linalg.norm(target - p) > (MY_ASSIST_HELD_TOL if settled else MY_ASSIST_LOST):
        my["assist_block"] = True                           # 沒夾好：手張開再夾一次
        _my_detach("沒有夾在手指中間" if settled or lifting else "物體被卡住，離夾爪太遠")
        return
    v_tcp = (tcp - last_tcp) / max(dt, 1e-3)
    v = v_tcp + (target - p) / MY_ASSIST_TAU
    v[2] += 9.81 * dt                                      # 抵銷這一步的重力，物體不會比目標位置低一截
    n = np.linalg.norm(v)
    if n > 1.5:
        v *= 1.5 / n
    w = np.clip(_my_rot_error(_my_quat_mul(rot, rel_q), q) / MY_ASSIST_TAU, -6.0, 6.0)
    my_objects_view.set_velocities(np.concatenate([v, w])[None], indices=np.array([i]))
    my["attached"] = (i, rel_p, rel_q, tcp.copy())


# ------------------------------------------------------------
# 7. 遊戲：把物體放進籃子
# ------------------------------------------------------------
def _my_object_states():
    pos, _ = my_objects_view.get_world_poses()
    vel = my_objects_view.get_velocities()
    return np.asarray(pos, dtype=float).reshape(-1, 3), np.asarray(vel, dtype=float).reshape(-1, 6)


def _my_place_object(i, xy):
    if my["attached"] is not None and my["attached"][0] == i:
        _my_detach("物體重新放置")
    o = MY_OBJECTS[i]
    pos, rot = my_objects_view.get_world_poses()
    pos = np.asarray(pos, dtype=float).reshape(-1, 3)
    rot = np.asarray(rot, dtype=float).reshape(-1, 4)
    pos[i] = [xy[0], xy[1], _TABLE_Z + o["size"][2] / 2 + 0.003]
    rot[i] = o.get("quat", (1.0, 0.0, 0.0, 0.0))
    my_objects_view.set_world_poses(positions=pos[i:i + 1], orientations=rot[i:i + 1], indices=np.array([i]))
    my_objects_view.set_velocities(np.zeros((1, 6)), indices=np.array([i]))


def _my_in_goal(p, size_z=0.0):
    return rules.in_basket(p, size_z, MY_GOAL, _TABLE_Z)


def _my_near_basket(xy, r):
    return rules.near_basket(xy, r, MY_GOAL)


def _my_spawn_xy(i, tcp, others):
    for _ in range(200):
        xy = _my_rng.uniform(MY_SPAWN_MIN, MY_SPAWN_MAX)
        p = np.array([xy[0], xy[1], _TABLE_Z + 0.05])
        if _my_near_basket(xy, rules.footprint_radius(MY_OBJECTS[i])) or np.linalg.norm(xy - tcp[:2]) < 0.12:
            continue
        if any(np.linalg.norm(xy - q[:2]) < 0.17 for k, q in enumerate(others) if k != i):
            continue
        if _my_reach_dist(p + np.array([0, 0, 0.03])) < _my_reach_limit(p) - 0.04:
            return xy
    return np.array(MY_OBJECTS[i]["xy"])


def my_reset_game():
    g = my["game"]
    if not MY_GAME_ENABLED:
        g["state"] = "off"
        return
    for i, o in enumerate(MY_OBJECTS):
        _my_place_object(i, o["xy"])
    g.update(state="playing", score=0, elapsed=0.0, started=False, held=None, settle={}, fallen={})
    print("[MY] 遊戲重置：物體放回桌上，夾起來放進籃子")


def _my_game_step(dt, tcp):
    g = my["game"]
    if g["state"] != "playing":
        return
    pos, vel = _my_object_states()
    if g["started"]:
        g["elapsed"] += dt
    held = None
    for i, o in enumerate(MY_OBJECTS):
        p, v = pos[i], vel[i]
        lifted = p[2] - (_TABLE_Z + o["size"][2] / 2) > MY_HELD_LIFT
        if lifted and np.linalg.norm(p - tcp) < MY_HELD_DIST:
            held = o["name"]
            g["started"] = True
        resting = np.linalg.norm(v[:3]) < MY_REST_SPEED
        # 放進籃子、停下來、而且已經鬆手 -> 得分（籃子裡斜靠著牆 / 疊在別的物體上也算，不用平放）
        attached = my["attached"] is not None and my["attached"][0] == i
        if _my_in_goal(p, o["size"][2]) and resting and not attached and np.linalg.norm(p - tcp) > 0.07:
            g["settle"][i] = g["settle"].get(i, 0.0) + dt
            if g["settle"][i] >= MY_GOAL_SETTLE_SEC:
                g["score"] += 1
                g["settle"][i] = 0.0
                print(f"[MY] {o['name']} 放進籃子！分數 {g['score']}")
                _my_place_object(i, _my_spawn_xy(i, tcp, pos))
        else:
            g["settle"][i] = 0.0
        # 掉到桌子外面 / 地上：1 秒後放回桌上（不計分）
        off = p[2] < _TABLE_Z - 0.03 or not (MY_TABLE["min"][0] - 0.1 < p[0] < MY_TABLE["max"][0] + 0.1)
        if off:
            g["fallen"][i] = g["fallen"].get(i, 0.0) + dt
            if g["fallen"][i] > 1.0:
                print(f"[MY] {o['name']} 掉下桌子，放回桌上")
                _my_place_object(i, _my_spawn_xy(i, tcp, pos))
                g["fallen"][i] = 0.0
        else:
            g["fallen"][i] = 0.0
    if held != g["held"]:
        print(f"[MY] 夾起 {held}" if held else f"[MY] 放開 {g['held']}")
    g["held"] = held


# ------------------------------------------------------------
# 8. UDP
# ------------------------------------------------------------
_my_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
    _my_sock.bind((MY_BIND_HOST, MY_CMD_PORT))
except OSError as e:
    _my_sock.close()
    _my_sock = None
    raise RuntimeError(f"[MY] UDP 埠 {MY_CMD_PORT} 綁定失敗（{e}）。之前的 Isaac Sim / 本腳本可能還開著，"
                       f"重跑 mm_gripper_setup.py 會關掉它") from e
_my_sock.setblocking(False)
print(f"[MY] 等待手勢指令 UDP {MY_BIND_HOST}:{MY_CMD_PORT}")


def my_go_home():
    """手臂回原位，視角也回到初始位置（H、雙手舉高、面板的「回原位」按鈕都走這裡）"""
    my["homing"] = True
    print("[MY] 回原位")
    my_reset_camera()


def _my_handle_event(msg):
    ev, eid = msg.get("event"), msg.get("event_id")
    if not ev or eid == my["last_event_id"]:
        return
    my["last_event_id"] = eid
    if ev == "home":
        my_go_home()
    elif ev == "reset_game":
        my_reset_game()
    elif ev == "reset_camera":
        my_reset_camera()


def _my_apply_params(params):
    """手勢端專業模式送來的參數（只接受 MY_TUNABLE 裡的，夾在上下限內）"""
    g = globals()
    for key, val in params.items():
        spec = MY_TUNABLE.get(key)
        try:
            val = float(np.clip(float(val), spec[1], spec[2])) if spec else None
        except (TypeError, ValueError):
            val = None
        if val is not None and abs(g[spec[0]] - val) > 1e-9:
            g[spec[0]] = val
            print(f"[MY] 參數 {key} = {val:g}")


def _my_poll_udp():
    while True:
        try:
            data, addr = _my_sock.recvfrom(4096)
        except (BlockingIOError, OSError):
            return
        try:
            msg = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            continue
        if not isinstance(msg, dict) or msg.get("type") != "cmd":
            continue
        if msg.get("sid") != my["sid"]:
            my["sid"], my["last_event_id"] = msg.get("sid"), msg.get("event_id")
            my["clutch_id"] = None                  # 手勢程式重開：離合重新開始
        my["peer"], my["cmd_t"] = addr, time.monotonic()
        my["cmd_count"] += 1
        c = my["cmd"]
        c["paused"] = bool(msg.get("paused"))
        c["clutch"] = bool(msg.get("clutch")) and not c["paused"]
        c["clutch_id"] = int(msg.get("clutch_id", 0) or 0)
        hand = msg.get("hand") or [0.0, 0.0, 0.0]
        c["hand"] = [float(v) for v in hand[:3]]
        c["cam_orbit"] = float(msg.get("cam_orbit", 0.0) or 0.0)
        c["cam_zoom"] = float(msg.get("cam_zoom", 0.0) or 0.0)
        if isinstance(msg.get("params"), dict):
            _my_apply_params(msg["params"])
        if msg.get("gift") is not None:
            _my_gifts.handle(msg["gift"])           # restore 立刻生效；apply 先下載，之後在 _my_step 放進場景
            _my_sync_gift_labels()
        if my["enabled"]:
            grip = msg.get("grip")
            if isinstance(grip, dict):
                for j in my["grip_cmd"]:
                    if isinstance(grip.get(j), (list, tuple)) and len(grip[j]) >= 2:
                        my["grip_cmd"][j] = np.array([float(grip[j][0]), float(grip[j][1])])
                grasp = msg.get("grasp")
                my["grasp_cmd"] = float(grasp) if isinstance(grasp, (int, float)) else None
        _my_handle_event(msg)


def _my_send_telem(tcp):
    if my["peer"] is None:
        return
    g = my["game"]
    meas = _my_measured_gripper()
    objs = []
    try:
        pos, _ = _my_object_states()
        objs = [{"name": o["name"], "pos": [round(float(v), 3) for v in pos[i]], "color": list(o["color"]),
                 "gift": my["gifts"].get(o["name"])}
                for i, o in enumerate(MY_OBJECTS)]
    except Exception:
        pass
    gifts = _my_gifts.state()
    msg = {
        "type": "telem",
        "tcp": [round(float(v), 4) for v in tcp],
        "target": [round(float(v), 4) for v in my["target_pos"]],
        "limit": [bool(v) for v in my["limit"]],
        "ws_min": MY_WS_MIN.tolist(), "ws_max": MY_WS_MAX.tolist(),
        "yaw_deg": (my_cam["azim"] + 180.0) % 360.0,
        "cam": {"azim": round(my_cam["azim"], 1), "elev": round(my_cam["elev"], 1), "dist": round(my_cam["dist"], 2)},
        "homing": my["homing"],
        "grip_meas": meas,
        "grab_ready": MY_OBJECTS[my["grab_ready"]]["name"] if my["grab_ready"] is not None else None,
        "attached": MY_OBJECTS[my["attached"][0]]["name"] if my["attached"] is not None else None,
        "grab_above": MY_OBJECTS[my["grab_above"]]["name"] if my["grab_above"] is not None else None,
        "assist_block": bool(my["assist_block"]),
        "slow": round(float(my["slow"]), 2),
        "params": {k: round(float(globals()[v[0]]), 4) for k, v in MY_TUNABLE.items()},
        "param_defaults": MY_PARAM_DEFAULTS,
        "gift_ack": gifts["gift_ack"], "gift_last": gifts["gift_last"], "gifts": gifts["gifts"],
        "game": {"state": g["state"], "score": g["score"], "elapsed": round(g["elapsed"], 1), "held": g["held"],
                 "goal": [float(MY_GOAL["center"][0]), float(MY_GOAL["center"][1]), float(MY_GOAL["half"])],
                 "goal_color": list(MY_BASKET_COLOR),
                 "table": [MY_TABLE["min"][:2].tolist(), MY_TABLE["max"][:2].tolist()], "table_z": _TABLE_Z,
                 "objects": objs},
    }
    try:
        _my_sock.sendto(json.dumps(msg, separators=(",", ":")).encode("utf-8"), my["peer"])
    except OSError:
        pass


# ------------------------------------------------------------
# 9. 每個 physics step
# ------------------------------------------------------------
def _my_init_state():
    q = robot.get_joint_positions(joint_indices=_my_arm_idx)
    if q is None:
        return False
    if _my_orient_wrist():
        return False                                # 第七軸剛轉過：下一步再讀姿態當作起點
    q = robot.get_joint_positions(joint_indices=_my_arm_idx)
    my["q_cmd"] = np.asarray(q, dtype=float).reshape(-1)[:7].copy()
    my["q_home"] = my["q_cmd"].copy()
    my["q_full_home"] = np.asarray(robot.get_joint_positions(), dtype=np.float32).reshape(1, -1).copy()   # NaN 復原用
    tcp, rot, _ = _my_read_tcp()
    my["home_tcp"] = _my_clamp_workspace(tcp)
    my["target_pos"] = my["home_tcp"].copy()
    my["target_rot"] = rot.copy()
    if not np.allclose(my["target_pos"], tcp, atol=1e-3):
        print(f"[MY] ⚠️ 初始末端 {np.round(tcp, 3)} 在工作空間外，目標拉回 {np.round(my['target_pos'], 3)}")
    _my_tune_gripper_damping()
    my_reset_game()
    print(f"[MY] 初始末端 {np.round(tcp, 3)}，控制開始")
    return True


def _my_follow_hand(dt):
    """離合握著：把 hand 的增量（換成世界座標）累加到 pending；回傳這一步要移動的位移"""
    c = my["cmd"]
    alive = time.monotonic() - my["cmd_t"] < MY_WATCHDOG_SEC
    if not (alive and c["clutch"] and my["enabled"]):
        my["last_hand"] = None
        my["pending"][:] = 0.0
        my["slow"] = 1.0
        return np.zeros(3)
    hand = np.asarray(c["hand"], dtype=float)
    if my["clutch_id"] != c["clutch_id"] or my["last_hand"] is None:
        my["clutch_id"] = c["clutch_id"]            # 新的一次握住：只記錄起點
        my["last_hand"] = hand
        my["pending"][:] = 0.0
        return np.zeros(3)
    d = hand - my["last_hand"]
    my["last_hand"] = hand
    if np.any(d):
        fwd, right = _my_control_axes()
        dw = d[0] * right + d[1] * np.array([0.0, 0.0, 1.0]) + d[2] * fwd
        my["slow"] = _my_approach_scale(my["target_pos"] + my["pending"], dw)
        my["pending"] += dw * my["slow"]
    step = my["pending"] * min(1.0, dt / max(MY_FOLLOW_TAU, 1e-3))
    n = np.linalg.norm(step)
    if n > MY_MAX_SPEED * dt:
        step *= MY_MAX_SPEED * dt / n
    return step


def _my_obstacles():
    """靠近減速要避開的物體（夾著的那個跟著夾爪走，不算）：[(中心 xy, 外接圓半徑, 頂面 z), ...]"""
    pos, quat = my_objects_view.get_world_poses()
    pos = np.asarray(pos, dtype=float).reshape(-1, 3)
    quat = np.asarray(quat, dtype=float).reshape(-1, 4)
    held = my["attached"][0] if my["attached"] is not None else None
    return [(pos[i][:2], rules.footprint_radius(o), _my_object_top(i, pos[i], quat[i]))
            for i, o in enumerate(MY_OBJECTS) if i != held]


def _my_approach_scale(p, dw):
    """目標點從 p 往 dw 移動：離障礙物越近、而且還在靠近，比例越小（離開時 1）"""
    obs = _my_obstacles()
    clr = lambda q: rules.clearance(q, MY_ASSIST_TIP_BELOW, MY_FINGER_R, obs, _TABLE_Z)  # noqa: E731
    return rules.approach_scale(clr(p), clr(p + dw), MY_SLOW_NEAR, MY_SLOW_FAR, MY_SLOW_MIN)


def _my_outline_group(key, rgba):
    """外框用 Kit 的「選取外框」，每種顏色一個 selection group（Kit 沒有取消註冊，重跑腳本時沿用同一個）"""
    groups = globals().setdefault("_my_outline_groups", {})
    if key not in groups:
        groups[key] = _my_usd_ctx.register_selection_group()
    if groups[key]:
        _my_usd_ctx.set_selection_group_outline_color(groups[key], rgba)
        _my_usd_ctx.set_selection_group_shade_color(groups[key], (0.0, 0.0, 0.0, 0.0))    # 只要外框，物體顏色不變
    return groups[key]


def _my_update_outlines():
    """夾爪對準（可以夾）的物體、夾著的物體加外框。點選 viewport 會把 group 重設成 0，所以每秒再設一次"""
    att = my["attached"][0] if my["attached"] is not None else None
    states = rules.outline_states(len(MY_OBJECTS), att, my["grab_ready"])
    now = time.monotonic()
    refresh = now - my.get("outline_t", -1e9) > 1.0
    for i, (o, st) in enumerate(zip(MY_OBJECTS, states)):
        visual = _my_gifts.visual_path(i)           # 換過外觀的物體：外框畫在顯示用的 Mesh 上
        if refresh or _my_outline_state.get(i) != (st, visual):
            _my_outline_state[i] = (st, visual)
            for path in (o["path"], visual) if visual else (o["path"],):
                _my_usd_ctx.set_selection_group(_my_outline_gid.get(st, 0), path)
    if refresh:
        my["outline_t"] = now


_my_usd_ctx = omni.usd.get_context()
_my_outline_state = {}
_my_outline_gid = {"idle": 0}
if MY_SHOW_OUTLINE:
    import carb.settings
    carb.settings.get_settings().set("/app/viewport/outline/enabled", True)   # viewport「顯示選取外框」要開著
    _my_outline_gid["ready"] = _my_outline_group("ready", MY_OUTLINE_READY)
    _my_outline_gid["held"] = _my_outline_group("held", MY_OUTLINE_HELD)


def _my_recover_from_nan():
    """物理模擬算出 NaN（零件卡死、受力爆掉）時，手臂 / 夾爪 / 物體重設回初始狀態，不用重開程式"""
    now = time.monotonic()
    if now - my.get("nan_t", -1e9) > 2.0:
        print("[MY] ⚠️ 物理模擬出現 NaN（零件卡住、受力爆掉），手臂 / 夾爪 / 物體重設回初始狀態")
    my["nan_t"] = now
    my["nan_count"] = my.get("nan_count", 0) + 1
    q = my["q_full_home"]
    zeros = np.zeros_like(q)
    robot.set_joint_positions(q)
    robot.set_joint_velocities(zeros)
    robot.set_joint_position_targets(q)
    robot.set_joint_velocity_targets(zeros)
    my["attached"], my["assist_block"] = None, False
    my["q_cmd"] = my["q_home"].copy()
    my["target_pos"] = my["home_tcp"].copy()
    my["pending"][:] = 0.0
    my["last_hand"], my["clutch_id"], my["homing"] = None, None, False
    for j in my["grip_cmd"]:
        my["grip_cmd"][j] = np.zeros(2)
    my["grip_target"] = {n: float(OPEN_POSITION.get(n, 0.0)) for n in _my_grip_names}
    for i, o in enumerate(MY_OBJECTS):
        _my_place_object(i, o["xy"])


def _my_ik(tcp, rot, r_off, dt, v_ff):
    pos_err = my["target_pos"] - tcp
    rot_err = _my_rot_error(my["target_rot"], rot)
    v = v_ff + MY_KP_POS * pos_err
    n = np.linalg.norm(v)
    if n > MY_MAX_LIN_VEL:
        v *= MY_MAX_LIN_VEL / n
    w = np.clip(MY_KP_ROT * rot_err, -MY_MAX_ANG_VEL, MY_MAX_ANG_VEL)
    jac = robot.get_jacobians()
    if jac is None:
        return
    jac = np.asarray(jac)
    J = (jac[0, _my_jac_idx] if jac.ndim == 4 else jac[_my_jac_idx])[:, _my_arm_idx].astype(float)
    J[:3] -= _my_skew(r_off) @ J[3:]
    J_pinv = J.T @ np.linalg.inv(J @ J.T + MY_DLS_DAMPING ** 2 * np.eye(6))
    dq = J_pinv @ np.concatenate([v, w])
    dq += (np.eye(7) - J_pinv @ J) @ (MY_NULLSPACE_GAIN * (my["q_home"] - my["q_cmd"]))
    q_meas = robot.get_joint_positions(joint_indices=_my_arm_idx)
    q_new = my["q_cmd"] + dq * dt
    if q_meas is not None:
        q_meas = np.asarray(q_meas, dtype=float).reshape(-1)[:7]
        lead = math.radians(MY_MAX_JOINT_LEAD_DEG)
        q_new = np.clip(q_new, q_meas - lead, q_meas + lead)
    my["q_cmd"] = np.clip(q_new, _my_lim[:, 0], _my_lim[:, 1])
    robot.set_joint_position_targets(my["q_cmd"].astype(np.float32), joint_indices=_my_arm_idx)
    if MY_SET_VELOCITY_TARGETS:
        robot.set_joint_velocity_targets(dq.astype(np.float32), joint_indices=_my_arm_idx)


def _my_step(dt):
    if dt <= 0:
        dt = 1.0 / 60.0
    if my["q_cmd"] is None:
        try:
            if not _my_init_state():
                return
        except Exception as e:
            now = time.monotonic()
            if now - my.get("init_err_t", -1e9) > 5.0:
                my["init_err_t"] = now
                if "_physics_view" in str(e):
                    print("[MY] ❌ robot 的 physics view 已失效（模擬中場景被改動 / 重新 Play 過），"
                          "請依序重跑 mm_gripper_setup.py -> mm_gripper_isaac_control.py")
                else:
                    print(f"[MY] 初始化失敗（{e}），持續重試中")
            return

    q_now = robot.get_joint_positions()
    if q_now is not None and not np.all(np.isfinite(np.asarray(q_now, dtype=float))):
        _my_recover_from_nan()
        return
    _my_poll_udp()
    c = my["cmd"]
    alive = time.monotonic() - my["cmd_t"] < MY_WATCHDOG_SEC and my["enabled"] and not c["paused"]
    _my_camera_step(dt, c["cam_orbit"] if alive else 0.0, c["cam_zoom"] if alive else 0.0)
    tcp, rot, r_off = _my_read_tcp()

    if my["homing"]:
        d = my["home_tcp"] - my["target_pos"]
        n = np.linalg.norm(d)
        stp = MY_HOME_SPEED * dt
        my["target_pos"] = my["home_tcp"].copy() if n <= stp else my["target_pos"] + d / n * stp
        v_ff = np.zeros(3) if n <= stp else d / n * MY_HOME_SPEED
        my["pending"][:] = 0.0
        my["last_hand"] = None
        if n <= stp:
            my["homing"] = False
            print("[MY] 已回到原位")
    else:
        step = _my_follow_hand(dt)
        push = my["pending"].copy()                 # 使用者想往哪個方向推（判斷「到達邊界」用）
        lag = my["target_pos"] - tcp
        stalled = np.zeros(3, dtype=bool)
        if np.linalg.norm(lag) > MY_STALL_LEAD:
            stalled = (step * lag > 0) & (np.abs(lag) > MY_STALL_LEAD * 0.5)
            step[stalled] = 0.0
        new_pos, hit = _my_move_target(my["target_pos"], step)
        moved = new_pos - my["target_pos"]
        my["pending"] -= step
        hit |= stalled
        my["pending"][hit] = 0.0                    # 撞牆那一軸丟掉剩下的位移：手退回來手臂立刻跟上
        my["limit"] = hit & (np.abs(push) > 1e-4)
        my["target_pos"] = new_pos
        v_ff = moved / dt

    lead = my["target_pos"] - tcp
    n = np.linalg.norm(lead)
    if n > MY_MAX_LEAD:
        my["target_pos"] = tcp + lead / n * MY_MAX_LEAD
        v_ff = np.zeros(3)

    _my_ik(tcp, rot, r_off, dt, v_ff)
    _my_gripper_step(dt)
    _my_grasp_assist(dt, tcp, rot)
    if MY_GAME_ENABLED:
        _my_game_step(dt, tcp)
    if _my_gifts.active or _my_gifts.pending:
        _gp, _gq = my_objects_view.get_world_poses()
        _my_gifts.step(_gp, _gq)                    # 顯示用的禮物模型跟著剛體走（物理本身沒變）
        _my_sync_gift_labels()
    _my_set_pos(_my_target_prim, my["target_pos"])
    _my_update_ring(tcp)
    if MY_SHOW_OUTLINE:
        _my_update_outlines()

    now = time.monotonic()
    if now - my["telem_t"] >= 1.0 / MY_TELEM_HZ:
        my["telem_t"] = now
        _my_send_telem(tcp)
        _my_update_ui(tcp, now)


# ------------------------------------------------------------
# 10. 狀態面板
# ------------------------------------------------------------
def _my_toggle_enabled():
    my["enabled"] = not my["enabled"]
    my["pending"][:] = 0.0
    _my_enable_btn.text = "暫停手勢輸入" if my["enabled"] else "恢復手勢輸入"


def _my_ui_color(hex_rgb):
    h = hex_rgb.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return 0xFF000000 | (b << 16) | (g << 8) | r


MY_UI = {k: _my_ui_color(v) for k, v in {
    "ivory": "#EDE6DA", "stone": "#A9A39A", "sage": "#A7B59C", "rose": "#C9A39E",
    "mist": "#94A9B8", "sand": "#D8C4A2", "clay": "#C08A84", "bg": "#3B3836", "btn": "#4A4643", "btn_hover": "#5C5651",
}.items()}
_MY_STYLE = {
    "Window": {"background_color": MY_UI["bg"]},
    "Label": {"color": MY_UI["ivory"], "font_size": 15},
    "Label::title": {"color": MY_UI["stone"], "font_size": 13},
    "Button": {"background_color": MY_UI["btn"], "border_radius": 4, "margin": 2},
    "Button:hovered": {"background_color": MY_UI["btn_hover"]},
    "Button.Label": {"color": MY_UI["ivory"], "font_size": 14},
}

my_window = ui.Window("MM 手勢遙控 · 夾爪版", width=480, height=360)
my_window.frame.set_style(_MY_STYLE)
with my_window.frame:
    with ui.VStack(spacing=4, height=0):
        _my_lbl = {}
        for key, title in (("link", "連線"), ("arm", "手臂"), ("grip", "夾爪"), ("cam", "視角"), ("game", "遊戲"),
                           ("gift", "禮物")):
            with ui.HStack(height=22, spacing=8):
                ui.Label(title, name="title", width=50)
                _my_lbl[key] = ui.Label("—", word_wrap=True)
        ui.Spacer(height=4)
        with ui.HStack(spacing=6, height=30):
            ui.Button("回原位", clicked_fn=my_go_home)
            ui.Button("重設視角", clicked_fn=my_reset_camera)
            ui.Button("重新開始", clicked_fn=my_reset_game)
        with ui.HStack(spacing=6, height=30):
            ui.Button("張開夾爪", clicked_fn=my_open_gripper)
            _my_enable_btn = ui.Button("暫停手勢輸入", clicked_fn=_my_toggle_enabled)
            ui.Button("復原禮物", clicked_fn=my_restore_gifts)


def _my_set_label(key, text, color):
    _my_lbl[key].text = text
    _my_lbl[key].set_style({"color": MY_UI[color]})


def _my_update_ui(tcp, now):
    age = now - my["cmd_t"]
    c = my["cmd"]
    if my["cmd_count"] == 0:
        _my_set_label("link", f"等待手勢程式（UDP {MY_CMD_PORT}）", "stone")
    elif age < MY_WATCHDOG_SEC:
        paused = c["paused"] or not my["enabled"]
        _my_set_label("link", f"已連線 {my['peer'][0]}" + ("　輸入暫停中" if paused else ""), "stone" if paused else "sage")
    else:
        _my_set_label("link", f"指令中斷 {age:.1f} 秒：手臂停住、夾爪維持", "clay")
    edge = my["limit"].any()
    state = "回原位中" if my["homing"] else ("跟隨中" if c["clutch"] and age < MY_WATCHDOG_SEC else "停住")
    _my_set_label("arm", f"{state}　末端 ({tcp[0]:.2f}, {tcp[1]:.2f}, {tcp[2]:.2f})" + ("　到達邊界" if edge else ""),
                  "clay" if edge else ("sage" if state == "跟隨中" else "stone"))
    gc = my["grip_cmd"]
    _my_set_label("grip", "　".join(f"{n} {gc[j][0] * 100:.0f}/{gc[j][1] * 100:.0f}%"
                                    for j, n in (("C", "拇指"), ("A", "食指"), ("B", "中指")))
                  + "　三指對稱", "rose")
    _my_set_label("cam", f"方位 {my_cam['azim']:.0f}°　距離 {my_cam['dist']:.2f} m", "mist")
    g = my["game"]
    _my_set_label("game", f"分數 {g['score']}　{int(g['elapsed']) // 60}:{int(g['elapsed']) % 60:02d}"
                  + (f"　夾著 {g['held']}" if g["held"] else ""), "sand")
    if my["gifts"]:
        _my_set_label("gift", "　".join(f"{n} → {label}" for n, label in my["gifts"].items()) + "　（外觀換了，物理不變）", "sage")
    elif _my_gifts.pending:
        _my_set_label("gift", "下載 / 讀取禮物模型中…", "sand")
    else:
        _my_set_label("gift", "原本的禮物（手機掃碼可換成自己拍的）", "stone")


_my_physics_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(_my_step)
print("[MY] 手勢遙控（夾爪版）已啟動。接著在另一個終端機執行 gesture_controller.py")
