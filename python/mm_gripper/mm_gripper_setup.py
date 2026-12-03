# ============================================================
# mm_gripper 專用初始化（Isaac Sim Script Editor 貼上執行，或由 launch_mm_gripper.py 執行）
#
# 以 mm_class/mm_setup.py 為基礎，多做「夾東西」需要的事。全部寫在 session layer：
# 存場景檔（Ctrl+S）時不會帶進 mm_demo.usd，關掉重開就恢復原狀。
# （例外是三個物體的位置 / 姿態 / 縮放、fr3_hand_tcp 的 translate，一定要寫在 root layer，原因見 _build_scene）
#   1. 停掉舊的 callback / 鍵盤訂閱 / 視窗 / UDP socket（mm_class、fr3_* 腳本留下的也一起停）
#   2. 停用場景殘留物（空殼剛體、舊測試標記）
#   3. 夾爪：取消碰撞體群組的 Instanceable、幫沒有碰撞體的手指補 Collider、綁高摩擦材質
#   4. 建一張桌子（靜態）+ 三個可以夾的物體（方塊 / 圓柱 / 長條）+ 籃子（四面矮牆，物體放進去就得分）
#   5. World / Articulation / 物體 RigidPrim，手臂回初始姿態、夾爪張開
#   6. 定義 mm_gripper_isaac_control.py 需要的共用變數：
#      robot / world / ARM_JOINT_NAMES / ARM_JOINT_LIMITS_DEG / GRIPPER_JOINT_NAMES /
#      OPEN_POSITION / CLOSE_POSITION / GRIPPER_JOINT_LIMITS_DEG / _set_joint_targets /
#      MY_TABLE / MY_GOAL / MY_OBJECTS / my_objects_view
#
# ⚠️ 新增 prim / 改物理設定都要在 Stop 狀態做（Play 中改會讓 robot 的 physics view 失效），
#    所以本檔一開始就 timeline.stop()，全部建好才 Play。
# ============================================================

import importlib
import os
import sys

import numpy as np
import carb.input
import omni.appwindow
import omni.timeline
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

try:
    from pxr import PhysxSchema
except ImportError:
    PhysxSchema = None

from isaacsim.core.api import World
from isaacsim.core.prims import Articulation, RigidPrim

# python.sh 與 Script Editor 都能找到同資料夾的場景主題模組。
_theme_source = globals().get("__file__")
_theme_dir = (os.path.dirname(os.path.abspath(_theme_source)) if _theme_source and os.path.isfile(_theme_source) else
              os.path.join(os.path.dirname(omni.usd.get_context().get_stage().GetRootLayer().realPath),
                           "python", "mm_gripper"))
if _theme_dir not in sys.path:
    sys.path.insert(0, _theme_dir)
import christmas_scene
importlib.reload(christmas_scene)       # Script Editor 修改主題後重跑即可生效

# ------------------------------------------------------------
# 0. 參數
# ------------------------------------------------------------
MY_SCENE_THEME = globals().get("MM_SCENE_THEME", os.environ.get("MM_SCENE_THEME", "christmas"))
if MY_SCENE_THEME not in ("christmas", "classic"):
    raise ValueError("MM_SCENE_THEME 必須是 christmas 或 classic")
ROBOT_PRIM_PATH = "/World/fr3"
GRIPPER_ROOT = "/World/fr3/a_FigV2ASM"
HOME_ARM_DEG = None                 # None = 場景 USD 存的姿態（TCP 約在 (0.52, 0.17, 0.48)）
# 三爪 TCP（同 Three_jaw_clamp/python/fr3_setup.py）：fr3_hand_tcp 原本在 fr3_hand 前方 0.1034 m（Franka 原廠兩指夾爪的 TCP），
#   只到三爪指尖那一節的關節；往指尖方向多 48 mm = 指墊接觸點。執行時搬，不改 mm_demo.usd。
#   夾爪朝下時，同一個手臂姿態的 TCP 比原本低 48 mm：mm_gripper_isaac_control.py 裡以 TCP 高度為準的參數都已換算過
MY_TCP_OFFSET_FROM_HAND = (0.0, 0.0, 0.1514)
TCP_PRIM_PATH = f"{ROBOT_PRIM_PATH}/fr3_hand_tcp"
TCP_JOINT_PATH = f"{ROBOT_PRIM_PATH}/fr3_hand/fr3_hand_tcp_joint"

DISABLE_EMPTY_RIGID_BODIES = True
DISABLE_PRIMS = ["/World/_grasp_point_test_markers", "/World/_npz_grasp_viz", "/World/mm_game"]
RENDER_MODE = "RealTimePathTracing"

MY_ROOT = "/World/mm_gripper"
FRICTION_MATERIAL_PATH = f"{MY_ROOT}/HighFriction"
STATIC_FRICTION = 1.5             # 高摩擦：夾住不容易滑（原本 1.0 / 0.9）
DYNAMIC_FRICTION = 1.3
CONTACT_OFFSET = 0.002
REST_OFFSET = 0.0
FINGER_COLLIDER_APPROX = "convexHull"
# 物理穩定（headless 實測：夾爪偏離圓柱 4 cm 往下壓時，C 爪被夾在手臂和圓柱頂面之間，C_3_Joint 速度
# 衝到 254 rad/s，接著整個模擬變成 NaN）：
GRIPPER_MAX_JOINT_VEL_DEG = 360.0      # 夾爪關節最快 360°/s（場景裡沒有上限）
MAX_DEPENETRATION_VEL = 0.5            # 零件互相穿透時最多用 0.5 m/s 推開（爆炸的主因是用超大速度彈開）
ARTICULATION_VEL_ITERS = 1             # TGS 求解器建議速度迭代 <= 1；場景設 16（啟動時那個 warning）

# 桌子（靜態方塊）：桌面高度 table_z，手臂夾東西時 TCP 不用貼地（貼地時手臂接近水平伸直，重力力矩撐不住）
# 原本 x 0.28~0.72、y ±0.42：手臂往前（靠近鏡頭）伸到桌子外面時，落點圓圈掉到地上看不到。
# 前面加長到 0.80（手臂最前面 0.75 + 落點圓圈）、左右加寬到 ±0.48，手臂工作空間（MY_WS_MIN / MY_WS_MAX）整個都在桌面上；
# 後面（靠近手臂底座）不變
MY_TABLE = {"min": np.array([0.28, -0.48, 0.0]), "max": np.array([0.80, 0.48, 0.12])}
MY_TABLE["z"] = float(MY_TABLE["max"][2])
# 籃子：把物體放進去就得分。half = 內側半寬（26 cm 見方），四面矮牆有碰撞（底就是桌面）。
#   牆不高（6 cm）：夾著物體不用抬很高就翻得過去；物體最長的長條（14 cm）斜著也放得進去
#   原本 22 cm 見方，小朋友常常放到牆上彈出去：加大到 26 cm
#   擺在桌子左後角（畫面左邊 = -y、後面 = -x），牆外側跟桌邊切齊：手臂往最左、最後面推到底就在籃子上方
#   （mm_gripper_isaac_control.py 還有「放進籃子輔助」：在籃子上方放手會被導進去）
MY_GOAL = {"half": 0.13, "wall": 0.012, "height": 0.06}
MY_GOAL["center"] = MY_TABLE["min"][:2] + MY_GOAL["half"] + MY_GOAL["wall"]       # (0.422, -0.338)
MY_BASKET_COLOR = (0.604, 0.443, 0.282)          # 藤編棕
MY_BASKET_FLOOR_COLOR = (0.769, 0.659, 0.510)
MY_TABLE_COLOR = (0.333, 0.314, 0.294)
if MY_SCENE_THEME == "christmas":
    MY_TABLE_COLOR = christmas_scene.TABLE_COLOR
    MY_BASKET_COLOR = christmas_scene.BASKET_COLOR
    MY_BASKET_FLOOR_COLOR = christmas_scene.BASKET_FLOOR_COLOR
# 夾爪方向：C 爪（對應大拇指）在遊戲相機預設視角裡的方向（度，從上面看）。
#   0 = 正對鏡頭（最靠近自己）、90 = 畫面正左、180 = 最遠。60 = 左前方：像把右手伸出去，拇指在左下、
#   食指 / 中指在右上，跟相機畫面裡看到的手一樣。mm_gripper_isaac_control.py 啟動時會轉第七軸（fr3_joint7）對到這個方向。
#   ⚠️ 第七軸原本是 0°，轉到 60 要用掉約 -102°（限位 ±172.8°）。手臂往畫面左邊移動時第七軸還要再轉，
#      角度設得更小（更靠近鏡頭，例如 30）的話，籃子那一帶第七軸會頂到限位
MY_C_JAW_VIEW_DEG = 60.0
MY_VIEW_AZIM_DEG = 0.0            # 遊戲相機預設方位角（mm_gripper_isaac_control.py 的 MY_ORBIT_AZIM_DEG 會用這個值）
MY_C_JAW_WORLD_DEG = None if MY_C_JAW_VIEW_DEG is None else MY_VIEW_AZIM_DEG - MY_C_JAW_VIEW_DEG   # 世界座標繞 z
# 可以夾的物體：名稱、形狀、尺寸 (m)、質量 (kg)、顏色（莫蘭迪）、初始位置 (x, y)、yaw（度，繞 z）
#   A/B 爪固定在三指 120° 對稱（mm_gripper_isaac_control.py 的 MY_SPREAD_FIXED）；長條的長軸（local y）
#   跟 C 爪的方向垂直（夾爪姿態固定朝下，長條這樣擺時三指都夾在窄邊兩側）
#   尺寸刻意做大、做輕（給小朋友玩）：夾爪張開時指尖圍成直徑約 15 cm 的圓，8 cm 的物體很好對準，
#   而且夠高，夾爪不用壓到很低就碰得到（5 cm -> 7 cm -> 9 cm：實測 7 cm 還是「碰不到」；後來 9 cm 整體縮小 10%）
#   顏色：三個各一種（紅 / 黃 / 藍），一眼分得出來
MY_OBJECTS = [
    {"name": "cube", "shape": "box", "size": (0.081, 0.081, 0.081), "mass": 0.04,
     "color": (0.851, 0.353, 0.290), "xy": (0.48, 0.06)},
    {"name": "cylinder", "shape": "cylinder", "size": (0.081, 0.081, 0.099), "mass": 0.04,
     "color": (0.925, 0.729, 0.235), "xy": (0.60, 0.24)},
    {"name": "bar", "shape": "box", "size": (0.054, 0.144, 0.054), "mass": 0.04,
     "color": (0.243, 0.553, 0.784), "xy": (0.37, 0.25),
     "yaw": 0.0 if MY_C_JAW_WORLD_DEG is None else MY_C_JAW_WORLD_DEG},
]
for _o in MY_OBJECTS:
    if MY_SCENE_THEME == "christmas":
        _o["color"] = christmas_scene.OBJECT_COLORS[_o["name"]]
    _o["path"] = f"{MY_ROOT}/{_o['name']}"
    _half = np.deg2rad(_o.get("yaw", 0.0)) / 2.0
    _o["quat"] = (float(np.cos(_half)), 0.0, 0.0, float(np.sin(_half)))     # (w, x, y, z)
    _o["home"] = np.array([_o["xy"][0], _o["xy"][1], MY_TABLE["z"] + _o["size"][2] / 2 + 0.002])

# ------------------------------------------------------------
# 1. 清除殘留狀態
# ------------------------------------------------------------
_input_iface = carb.input.acquire_input_interface()
_keyboard = omni.appwindow.get_default_app_window().get_keyboard()

for _n in ("_fr3_physics_sub", "_ik_physics_sub", "_auto_physics_sub", "_mm_physics_sub", "_my_physics_sub"):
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

for _n in ("fr3_window", "ik_window", "auto_window", "mm_window", "my_window", "control_window"):
    _w = globals().get(_n)
    if _w is not None:
        try:
            _w.visible = False
            _w.destroy()
        except Exception:
            pass
    globals()[_n] = None

for _n in ("_mm_sock", "_my_sock"):                  # 不關掉的話重跑控制腳本會綁不到埠
    if globals().get(_n) is not None:
        try:
            globals()[_n].close()
        except Exception:
            pass
        globals()[_n] = None

for _n in ("ik_targets_deg", "ik_state", "auto", "grip", "world", "robot", "mm", "my", "my_objects_view"):
    globals().pop(_n, None)

timeline = omni.timeline.get_timeline_interface()
timeline.stop()

_old_world = World.instance()
if _old_world is not None:
    _old_world.clear_instance()

stage = omni.usd.get_context().get_stage()
_session = stage.GetSessionLayer()

_render_root = stage.GetPrimAtPath("/Render")
if _render_root.IsValid():
    for _p in Usd.PrimRange(_render_root):
        _a = _p.GetAttribute("omni:rtx:rendermode")
        if _a.IsValid() and _a.Get() != RENDER_MODE:
            _a.Set(RENDER_MODE)

if not stage.GetPrimAtPath(ROBOT_PRIM_PATH).IsValid():
    print("[錯誤] 找不到手臂，/World 底下有：", [str(c.GetPath()) for c in stage.GetPrimAtPath("/World").GetChildren()])
    raise RuntimeError(f"ROBOT_PRIM_PATH 無效: {ROBOT_PRIM_PATH}")


# ------------------------------------------------------------
# 2. 停用場景殘留物
# ------------------------------------------------------------
def _is_empty_rigid_body(prim):
    if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        return False
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Gprim) or p.HasAPI(UsdPhysics.CollisionAPI):
            return False
    return True


def _disable_leftovers():
    targets = []
    if DISABLE_EMPTY_RIGID_BODIES:
        for child in stage.GetPrimAtPath("/World").GetChildren():
            if str(child.GetPath()) not in (ROBOT_PRIM_PATH, MY_ROOT) and _is_empty_rigid_body(child):
                targets.append(child)
    for path in DISABLE_PRIMS:
        p = stage.GetPrimAtPath(path)
        if p.IsValid():
            targets.append(p)
    if targets:
        for p in targets:
            p.SetActive(False)
        print(f"[場景] 停用 {len(targets)} 個殘留 prim（只在這次執行）：", ", ".join(p.GetName() for p in targets))


# ------------------------------------------------------------
# 3. 夾爪物理 + 4. 桌子 / 物體
# ------------------------------------------------------------
def _material():
    mat = UsdShade.Material.Define(stage, FRICTION_MATERIAL_PATH)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr().Set(STATIC_FRICTION)
    api.CreateDynamicFrictionAttr().Set(DYNAMIC_FRICTION)
    api.CreateRestitutionAttr().Set(0.0)
    if PhysxSchema is not None:
        px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
        px.CreateFrictionCombineModeAttr().Set("max")
        px.CreateRestitutionCombineModeAttr().Set("min")
    return mat


def _bind(prim, mat):
    """物理材質綁定的 purpose 一定要是 physics"""
    UsdShade.MaterialBindingAPI.Apply(prim)
    UsdShade.MaterialBindingAPI(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def _offsets(prim):
    if PhysxSchema is not None:
        px = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        px.CreateContactOffsetAttr().Set(CONTACT_OFFSET)
        px.CreateRestOffsetAttr().Set(REST_OFFSET)


def _setup_gripper(mat):
    """同 fr3_setup.py：碰撞體群組是 instanceable（唯讀 proxy），取消後材質 / 接觸偏移才寫得進去"""
    gripper = stage.GetPrimAtPath(GRIPPER_ROOT)
    if not gripper.IsValid():
        print(f"[夾爪] 找不到 {GRIPPER_ROOT}，略過夾爪物理設定")
        return
    n_deinst = 0
    for _ in range(5):
        roots = {}
        for p in Usd.PrimRange(gripper, Usd.TraverseInstanceProxies()):
            if p.IsInstanceProxy() and p.HasAPI(UsdPhysics.CollisionAPI):
                r = p
                while r and r.IsInstanceProxy():
                    r = r.GetParent()
                roots[str(r.GetPath())] = r
        if not roots:
            break
        for r in roots.values():
            r.SetInstanceable(False)
            n_deinst += 1
    n_cols, n_added = 0, 0
    for link in [p for p in Usd.PrimRange(gripper) if p != gripper and p.HasAPI(UsdPhysics.RigidBodyAPI)]:
        cols = [p for p in Usd.PrimRange(link) if p.HasAPI(UsdPhysics.CollisionAPI)]
        if not cols:
            for m in [p for p in Usd.PrimRange(link) if p.IsA(UsdGeom.Mesh)]:
                UsdPhysics.CollisionAPI.Apply(m)
                UsdPhysics.MeshCollisionAPI.Apply(m).CreateApproximationAttr().Set(FINGER_COLLIDER_APPROX)
                n_added += 1
            cols = [p for p in Usd.PrimRange(link) if p.HasAPI(UsdPhysics.CollisionAPI)]
        for c in cols:
            _bind(c, mat)
            _offsets(c)
        n_cols += len(cols)
    print(f"[夾爪] 取消 {n_deinst} 個 instanceable 碰撞群組、補 {n_added} 個碰撞體、{n_cols} 個碰撞體綁高摩擦材質")
    _stabilize(gripper)


def _stabilize(gripper):
    """物理穩定設定（見參數區說明）"""
    if PhysxSchema is None:
        return
    n_j = n_b = 0
    for p in Usd.PrimRange(gripper):
        if p.IsA(UsdPhysics.RevoluteJoint):
            PhysxSchema.PhysxJointAPI.Apply(p).CreateMaxJointVelocityAttr().Set(GRIPPER_MAX_JOINT_VEL_DEG)
            n_j += 1
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateMaxDepenetrationVelocityAttr().Set(MAX_DEPENETRATION_VEL)
            n_b += 1
    root = stage.GetPrimAtPath(ROBOT_PRIM_PATH)
    for p in Usd.PrimRange(root):
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            PhysxSchema.PhysxArticulationAPI.Apply(p).CreateSolverVelocityIterationCountAttr().Set(ARTICULATION_VEL_ITERS)
    print(f"[物理] 夾爪 {n_j} 個關節限速 {GRIPPER_MAX_JOINT_VEL_DEG:.0f}°/s、{n_b} 個連桿穿透彈開速度上限 "
          f"{MAX_DEPENETRATION_VEL} m/s、手臂速度迭代 {ARTICULATION_VEL_ITERS}")


def _xform(prim, pos, scale=None, quat=(1.0, 0.0, 0.0, 0.0)):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    xf.AddOrientOp().Set(Gf.Quatf(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])))
    if scale is not None:
        xf.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))


def _color(gprim, rgb, opacity=1.0):
    gprim.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*rgb)]))
    gprim.CreateDisplayOpacityAttr(Vt.FloatArray([opacity]))


def _build_scene(mat):
    UsdGeom.Xform.Define(stage, MY_ROOT)
    # 桌子：size 1 的 Cube 用 scale 撐成長方體（PhysX 的 box collider 支援非等比縮放）
    lo, hi = MY_TABLE["min"], MY_TABLE["max"]
    table = UsdGeom.Cube.Define(stage, f"{MY_ROOT}/table")
    table.CreateSizeAttr(1.0)
    _xform(table.GetPrim(), (lo + hi) / 2, hi - lo)
    _color(table, MY_TABLE_COLOR)
    UsdPhysics.CollisionAPI.Apply(table.GetPrim())
    _bind(table.GetPrim(), mat)
    # 籃子：底（薄片，只是顏色，底的碰撞就是桌面）+ 四面牆（靜態碰撞）
    g = MY_GOAL
    cx, cy, half, th, ht = g["center"][0], g["center"][1], g["half"], g["wall"], g["height"]
    goal = UsdGeom.Cube.Define(stage, f"{MY_ROOT}/goal")
    goal.CreateSizeAttr(1.0)
    _xform(goal.GetPrim(), (cx, cy, MY_TABLE["z"] + 0.001), (2 * half, 2 * half, 0.002))
    _color(goal, MY_BASKET_FLOOR_COLOR)
    out = half + th                              # 牆外側
    zc = MY_TABLE["z"] + ht / 2
    for name, pos, size in (("wall_xn", (cx - half - th / 2, cy, zc), (th, 2 * out, ht)),
                            ("wall_xp", (cx + half + th / 2, cy, zc), (th, 2 * out, ht)),
                            ("wall_yn", (cx, cy - half - th / 2, zc), (2 * half, th, ht)),
                            ("wall_yp", (cx, cy + half + th / 2, zc), (2 * half, th, ht))):
        wall = UsdGeom.Cube.Define(stage, f"{MY_ROOT}/basket/{name}")
        wall.CreateSizeAttr(1.0)
        _xform(wall.GetPrim(), pos, size)
        _color(wall, MY_BASKET_COLOR)
        UsdPhysics.CollisionAPI.Apply(wall.GetPrim())
        _bind(wall.GetPrim(), mat)
        _offsets(wall.GetPrim())
    # 物體
    for o in MY_OBJECTS:
        if o["shape"] == "cylinder":
            geom = UsdGeom.Cylinder.Define(stage, o["path"])
            geom.CreateRadiusAttr(o["size"][0] / 2)
            geom.CreateHeightAttr(o["size"][2])
            geom.CreateAxisAttr(UsdGeom.Tokens.z)
        else:
            geom = UsdGeom.Cube.Define(stage, o["path"])
            geom.CreateSizeAttr(1.0)
        _color(geom, o["color"])
        prim = geom.GetPrim()
        # ⚠️ 會動的物體，位置 / 姿態 / 縮放一定要寫在 root layer（預設的 edit target），不能寫在 session layer：
        # PhysX 每一步把模擬結果寫回 edit target，session layer 比較強，只要它有 xformOp 的值，畫面上的物體
        # 就永遠停在初始位置。物理上的物體早就被夾爪推走了，看得到的只是殘影，怎麼夾都「碰不到」
        # （headless 只看物理座標測不出來，要看畫面）
        _spec = _session.GetPrimAtPath(prim.GetPath())
        for _name in [p.name for p in _spec.properties if p.name.startswith("xformOp")] if _spec else []:
            _spec.RemoveProperty(_spec.properties[_name])       # 同一個場景裡跑過舊版 setup 留下的
        with Usd.EditContext(stage, stage.GetRootLayer()):
            _xform(prim, o["home"], None if o["shape"] == "cylinder" else o["size"], o["quat"])
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr().Set(float(o["mass"]))
        if PhysxSchema is not None:
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateMaxDepenetrationVelocityAttr().Set(MAX_DEPENETRATION_VEL)
        _bind(prim, mat)
        _offsets(prim)
    print(f"[場景] 桌子（桌面 z={MY_TABLE['z']:.2f}）、籃子、物體 {[o['name'] for o in MY_OBJECTS]}")


def _setup_tcp():
    """把 fr3_hand_tcp 的固定關節與節點姿態搬到 MY_TCP_OFFSET_FROM_HAND（兩邊一起改，PhysX 才不會把它拉回去）"""
    joint = stage.GetPrimAtPath(TCP_JOINT_PATH)
    tcp = stage.GetPrimAtPath(TCP_PRIM_PATH)
    if not joint.IsValid() or not tcp.IsValid():
        print(f"[TCP] 找不到 {TCP_JOINT_PATH} 或 {TCP_PRIM_PATH}，TCP 維持場景原本的位置")
        return
    off = Gf.Vec3f(*MY_TCP_OFFSET_FROM_HAND)
    old = UsdPhysics.FixedJoint(joint).GetLocalPos0Attr().Get()
    UsdPhysics.FixedJoint(joint).GetLocalPos0Attr().Set(off)
    hand = UsdGeom.XformCache().GetLocalToWorldTransform(joint.GetParent())
    p = hand.Transform(Gf.Vec3d(*MY_TCP_OFFSET_FROM_HAND))
    local = UsdGeom.XformCache().GetLocalToWorldTransform(tcp.GetParent()).GetInverse().Transform(p)
    # translate 寫在 root layer：fr3_hand_tcp 是 PhysX 會動的連桿，session layer 有值的話合成後的 USD 姿態
    # 會一直停在初始位置（同 _build_scene 的物體）。固定關節的 localPos0 PhysX 不會改，留在 session layer
    with Usd.EditContext(stage, stage.GetRootLayer()):
        for op in UsdGeom.Xformable(tcp).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                op.Set(Gf.Vec3f(local) if op.GetPrecision() == UsdGeom.XformOp.PrecisionFloat else local)
                break
    print(f"[TCP] fr3_hand_tcp 相對 fr3_hand：{tuple(round(v, 4) for v in old)} -> {MY_TCP_OFFSET_FROM_HAND}")


with Usd.EditContext(stage, _session):
    christmas_scene.clear_christmas_scene(stage)
    _disable_leftovers()
    _mat = _material()
    _setup_gripper(_mat)
    _build_scene(_mat)
    _setup_tcp()
    if MY_SCENE_THEME == "christmas":
        christmas_scene.apply_christmas_scene(stage, MY_TABLE, MY_GOAL, MY_OBJECTS)
    print(f"[場景] 主題：{'聖誕禮物工坊' if MY_SCENE_THEME == 'christmas' else '原始場景'}")

# ------------------------------------------------------------
# 5. World / 機器人 / 物體
# ------------------------------------------------------------
world = World(stage_units_in_meters=1.0)
robot = Articulation(prim_paths_expr=ROBOT_PRIM_PATH, name="fr3_robot")
world.scene.add(robot)
my_objects_view = RigidPrim(prim_paths_expr=[o["path"] for o in MY_OBJECTS], name="mm_gripper_objects")
world.scene.add(my_objects_view)
world.reset()
timeline.play()
print("[初始化] DOF:", robot.dof_names)

ARM_JOINT_NAMES = [f"fr3_joint{i}" for i in range(1, 8)]
GRIPPER_JOINT_NAMES = ["A_1_Joint", "A_2_Joint", "A_3_Joint", "B_1_Joint", "B_2_Joint", "B_3_Joint",
                       "C_2_Joint", "C_3_Joint"]
OPEN_POSITION = {
    "A_1_Joint": -45.0, "A_2_Joint": -45.0, "A_3_Joint": 45.0,
    "B_1_Joint": 45.0, "B_2_Joint": -45.0, "B_3_Joint": 45.0,
    "C_2_Joint": -45.0, "C_3_Joint": 45.0,
}
CLOSE_POSITION = {
    "A_1_Joint": -45.0, "A_2_Joint": 15.0, "A_3_Joint": 30.0,
    "B_1_Joint": 45.0, "B_2_Joint": 15.0, "B_3_Joint": 30.0,
    "C_2_Joint": 15.0, "C_3_Joint": 30.0,
}
_FR3_LIMITS_FALLBACK_DEG = {
    "fr3_joint1": (-157.2, 157.2), "fr3_joint2": (-102.2, 102.2),
    "fr3_joint3": (-166.2, 166.2), "fr3_joint4": (-174.3, -8.7),
    "fr3_joint5": (-160.8, 160.8), "fr3_joint6": (31.2, 258.8),
    "fr3_joint7": (-172.8, 172.8),
}


def _read_limits_deg(names, fallback=None):
    try:
        lim = np.asarray(robot.get_dof_limits(), dtype=float).reshape(-1, len(robot.dof_names), 2)[0]
        return {n: tuple(float(v) for v in np.rad2deg(lim[robot.dof_names.index(n)])) for n in names}
    except Exception as e:
        print(f"[限位] 讀取 articulation 限位失敗（{e}）")
        return dict(fallback or {})


ARM_JOINT_LIMITS_DEG = _read_limits_deg(ARM_JOINT_NAMES, _FR3_LIMITS_FALLBACK_DEG)
GRIPPER_JOINT_LIMITS_DEG = _read_limits_deg(GRIPPER_JOINT_NAMES)


def _set_joint_targets(name_value_dict, degrees=True):
    names = list(name_value_dict.keys())
    values = np.array(list(name_value_dict.values()), dtype=np.float32)
    if degrees:
        values = np.deg2rad(values)
    robot.set_joint_position_targets(values, joint_indices=np.array([robot.dof_names.index(n) for n in names]))


def get_current_arm_angles_deg():
    idx = np.array([robot.dof_names.index(n) for n in ARM_JOINT_NAMES])
    return np.rad2deg(np.asarray(robot.get_joint_positions(joint_indices=idx)).reshape(-1))


def _apply_home_pose():
    num_dof = len(robot.dof_names)
    q = np.asarray(robot.get_joint_positions(), dtype=np.float32).reshape(1, num_dof).copy()
    if HOME_ARM_DEG is not None:
        for n, v in zip(ARM_JOINT_NAMES, HOME_ARM_DEG):
            lo, hi = ARM_JOINT_LIMITS_DEG[n]
            q[0, robot.dof_names.index(n)] = np.deg2rad(np.clip(v, lo, hi))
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


_apply_home_pose()
print("[初始化] 完成。接著執行 mm_gripper_isaac_control.py")
