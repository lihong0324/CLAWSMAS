# ============================================================
# mm_gripper Isaac Sim 端啟動腳本（用 Isaac Sim 的 python.sh 執行，不是貼進 Script Editor）
#
#   ~/isaacsim6.0.1/python.sh python/mm_gripper/launch_mm_gripper.py
#   ~/isaacsim6.0.1/python.sh python/mm_gripper/launch_mm_gripper.py --headless     # 不開視窗（測試 / 遠端用）
#   ~/isaacsim6.0.1/python.sh python/mm_gripper/launch_mm_gripper.py --game-view    # 只顯示遊玩畫面（隱藏選單 / 面板）
#   ~/isaacsim6.0.1/python.sh python/mm_gripper/launch_mm_gripper.py --eco          # 省電模式（筆電太燙時；或 MM_ECO=1，見 isaac_eco.py）
#       執行中按 F7 = 隱藏 / 顯示介面、F11 = 全螢幕（Isaac Sim 內建，不加 --game-view 也能用）
#
# 開啟 mm_demo.usd -> exec mm_gripper_setup.py -> exec mm_gripper_isaac_control.py（共用同一個 global 空間，
# 等同在 Script Editor 依序貼上），然後保持模擬運作。手勢端另外開終端機跑 gesture_controller.py，
# 或直接用 run_mm_gripper.sh 兩邊一起開。
# ============================================================

import argparse
import os
import sys

from display_layout import parse_geometry

# 只取本腳本的顯示參數；Kit 的其他參數仍原封不動交給 SimulationApp。
display_parser = argparse.ArgumentParser(add_help=False)
display_parser.add_argument("--window-geometry", type=parse_geometry)
display_parser.add_argument("--fullscreen", action="store_true")
display_parser.add_argument("--dashboard", action="store_true")
display_parser.add_argument("--max-fps", type=float, default=None,
                            help="Isaac 每秒最多畫幾張（預設 30、省電模式 20，環境變數 MM_ISAAC_FPS；0 = 不限）")
display_parser.add_argument("--scene-theme", choices=("christmas", "classic"),
                            default=os.environ.get("MM_SCENE_THEME", "christmas"))
display_args, _ = display_parser.parse_known_args()

MM_DIR = os.path.dirname(os.path.abspath(__file__))              # python/mm_gripper/
PY_DIR = os.path.dirname(MM_DIR)                                 # python/
sys.path.insert(0, PY_DIR)
from isaac_eco import ECO_MAX_FPS, ECO_RESOLUTION_SCALE, apply_eco_render, eco_requested  # noqa: E402

ECO = eco_requested(sys.argv, os.environ)
if display_args.max_fps is None:           # 指令列 > MM_ISAAC_FPS > 省電模式 20 / 一般 30
    display_args.max_fps = float(os.environ.get("MM_ISAAC_FPS") or (ECO_MAX_FPS if ECO else 30))

from isaacsim import SimulationApp

from isaac_cjk_font import chinese_font_args  # noqa: E402  面板中文字型（python.sh 啟動時預設沒有）

# python.sh 的 app 預設沒載入 Script Editor（Full 版才有），手動啟用，Window 選單才找得到
HEADLESS = "--headless" in sys.argv
# Kit 的 hideUi 會連自訂儀表板一起隱藏；儀表板自行隱藏編輯器視窗。
GAME_VIEW = "--game-view" in sys.argv and not display_args.dashboard
launch_config = {"headless": HEADLESS, "width": 1920, "height": 1080,
                 "extra_args": chinese_font_args() + ["--enable", "omni.kit.window.script_editor"]}
if display_args.window_geometry is not None and not HEADLESS:
    g = display_args.window_geometry
    launch_config.update(window_width=g.width, window_height=g.height)
simulation_app = SimulationApp(launch_config)

import omni.kit.app  # noqa: E402
import omni.usd  # noqa: E402
from isaac_realtime import RealtimeStepper  # noqa: E402

USD_FILE_PATH = os.path.normpath(os.path.join(PY_DIR, "..", "mm_demo.usd"))
for _arg in sys.argv[1:]:
    if _arg.endswith((".usd", ".usda", ".usdc")):
        USD_FILE_PATH = os.path.abspath(_arg)

SCRIPT_FILES = [
    os.path.join(MM_DIR, "mm_gripper_setup.py"),     # 桌子 / 物體 / 夾爪物理都在這裡建（session layer）
    os.path.join(MM_DIR, "mm_gripper_isaac_control.py"),
]

for p in [USD_FILE_PATH] + SCRIPT_FILES:
    if not os.path.isfile(p):
        raise FileNotFoundError(p)

app = omni.kit.app.get_app()
if not HEADLESS and (display_args.window_geometry is not None or display_args.fullscreen):
    import omni.appwindow
    app_window = omni.appwindow.get_default_app_window()
    app_window.set_fullscreen(False)
    app_window.restore_window()
    if display_args.window_geometry is not None:
        g = display_args.window_geometry
        app_window.resize(g.width, g.height)
        app_window.move(g.x, g.y)
    app.update()                       # 移動完成後才進全螢幕，使用目標螢幕
    if display_args.fullscreen:
        app_window.set_fullscreen(True)
usd_context = omni.usd.get_context()
print(f"[MY] 開啟場景 {USD_FILE_PATH}")
usd_context.open_stage(USD_FILE_PATH)
for _ in range(60):                    # 等資產串流載入
    app.update()
if usd_context.get_stage() is None:
    raise RuntimeError(f"場景開啟失敗: {USD_FILE_PATH}")

shared_globals = {"__name__": "__main__", "MM_SCENE_THEME": display_args.scene_theme}
for script_path in SCRIPT_FILES:
    print(f"\n========== 執行: {script_path} ==========")
    shared_globals["__file__"] = script_path            # 讓腳本找得到同資料夾的模組（game_rules.py）
    with open(script_path, "r", encoding="utf-8") as f:
        exec(compile(f.read(), script_path, "exec"), shared_globals)
    for _ in range(5):
        app.update()

if GAME_VIEW and not HEADLESS:
    # 跟按 F7 一樣（Window > UI Toggle Visibility）：只剩 Viewport，再按一次 F7 就恢復
    try:
        import omni.kit.actions.core
        omni.kit.actions.core.get_action_registry().get_action("omni.kit.ui.actions", "toggle_ui").execute()
    except Exception as e:
        import carb.settings
        carb.settings.get_settings().set("/app/window/hideUi", True)
        print(f"[MY] toggle_ui 動作不可用（{e}），改用 /app/window/hideUi")
    if not display_args.dashboard:
        print("[MY] 只顯示遊玩畫面：F7 = 顯示 / 隱藏介面，F11 = 全螢幕")

if ECO:
    # 儀表板每次調整大小都會重設成 MY_RENDER_SCALE（控制腳本裡是 0.8）：省電模式要蓋掉它，不然雙螢幕又變回 0.8
    shared_globals["MY_RENDER_SCALE"] = ECO_RESOLUTION_SCALE

dashboard = None
if display_args.dashboard and not HEADLESS:
    from isaac_dashboard import IsaacDashboard
    dashboard = IsaacDashboard(shared_globals)
    print("[MY] 螢幕 1：即時夾爪場景、分數與任務資訊；F11 = 全螢幕")

if ECO and not HEADLESS:
    n = apply_eco_render()
    print(f"[MY] 省電模式：{n} 個 Viewport 解析度 ×0.5、關掉反射 / 半透明 / 環境光遮蔽 / 間接光")

stepper = RealtimeStepper(shared_globals.get("world"), max_fps=display_args.max_fps)   # 模擬跟上真實時間、限制每秒張數（見 isaac_realtime.py）
print(f"[MY] Isaac 每秒最多畫 {display_args.max_fps:g} 張" if display_args.max_fps else "[MY] Isaac 每秒張數不限")
resume_if_paused = shared_globals.get("my_resume_if_paused")
print("\n[MY] Isaac Sim 端就緒，等待手勢程式連線。")
try:
    while simulation_app.is_running():
        if resume_if_paused is not None:
            resume_if_paused()             # Isaac 視窗按空白鍵會暫停模擬：馬上繼續（見 mm_gripper_isaac_control.py）
        stepper.update(app)
        if dashboard is not None:
            dashboard.update()
finally:
    if dashboard is not None:
        dashboard.close()
    sock = shared_globals.get("_my_sock")
    if sock is not None:
        sock.close()
    simulation_app.close()
