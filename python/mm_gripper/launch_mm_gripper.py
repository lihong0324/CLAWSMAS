# ============================================================
# mm_gripper Isaac Sim 端啟動腳本（用 Isaac Sim 的 python.sh 執行，不是貼進 Script Editor）
#
#   ~/isaacsim6.0.1/python.sh python/mm_gripper/launch_mm_gripper.py
#   ~/isaacsim6.0.1/python.sh python/mm_gripper/launch_mm_gripper.py --headless     # 不開視窗（測試 / 遠端用）
#   ~/isaacsim6.0.1/python.sh python/mm_gripper/launch_mm_gripper.py --game-view    # 只顯示遊玩畫面（隱藏選單 / 面板）
#       執行中按 F7 = 隱藏 / 顯示介面、F11 = 全螢幕（Isaac Sim 內建，不加 --game-view 也能用）
#
# 開啟 mm_demo.usd -> exec mm_gripper_setup.py -> exec mm_gripper_isaac_control.py（共用同一個 global 空間，
# 等同在 Script Editor 依序貼上），然後保持模擬運作。手勢端另外開終端機跑 gesture_controller.py，
# 或直接用 run_mm_gripper.sh 兩邊一起開。
# ============================================================

import os
import sys

from isaacsim import SimulationApp

MM_DIR = os.path.dirname(os.path.abspath(__file__))              # python/mm_gripper/
PY_DIR = os.path.dirname(MM_DIR)                                 # python/
sys.path.insert(0, PY_DIR)
from isaac_cjk_font import chinese_font_args  # noqa: E402  面板中文字型（python.sh 啟動時預設沒有）

# python.sh 的 app 預設沒載入 Script Editor（Full 版才有），手動啟用，Window 選單才找得到
HEADLESS = "--headless" in sys.argv
GAME_VIEW = "--game-view" in sys.argv
simulation_app = SimulationApp({"headless": HEADLESS, "width": 1920, "height": 1080,
                                "extra_args": chinese_font_args() + ["--enable", "omni.kit.window.script_editor"]})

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
usd_context = omni.usd.get_context()
print(f"[MY] 開啟場景 {USD_FILE_PATH}")
usd_context.open_stage(USD_FILE_PATH)
for _ in range(60):                    # 等資產串流載入
    app.update()
if usd_context.get_stage() is None:
    raise RuntimeError(f"場景開啟失敗: {USD_FILE_PATH}")

shared_globals = {"__name__": "__main__"}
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
    print("[MY] 只顯示遊玩畫面：F7 = 顯示 / 隱藏介面，F11 = 全螢幕")

stepper = RealtimeStepper(shared_globals.get("world"))     # 模擬跟上真實時間（見 isaac_realtime.py）
print("\n[MY] Isaac Sim 端就緒，等待手勢程式連線。")
while simulation_app.is_running():
    stepper.update(app)

sock = shared_globals.get("_my_sock")
if sock is not None:
    sock.close()
simulation_app.close()
