# ============================================================
# python.sh 啟動 Isaac Sim 時，讓 omni.ui 面板能顯示中文（給 launch_*.py 用，不是貼進 Script Editor）
#
# 用 isaac-sim.sh（Full 版）開時中文正常，是因為那邊在 Preferences > Language 選了繁體中文，
# 啟用了 omni.kit.language.traditional_chinese（從 registry 裝到 ~/.local/share/ov/data/exts/v2/），
# 它在啟動時把 /app/font/customFontPath 換成 NotoSansTC、載入 Big5 字元表。
# python.sh + SimulationApp 用的是另一套 app 設定（Isaac-Sim Python），沒有這個擴充，中文會變成 ???；
# 字型只在啟動時載入，之後才設定沒有用，所以要在建立 SimulationApp 時用啟動參數帶進去：
#
#   from isaac_cjk_font import chinese_font_args
#   simulation_app = SimulationApp({..., "extra_args": chinese_font_args()})
#
# 注意 Big5 字元表沒有 emoji 和 ✓ 這類符號：會再加上專案的字元表 python/data/isaac_cjk_chars.txt，
# 字型裡沒有的字（例如 ⚠️）還是會顯示成 ?。
# 沒有語言擴充時，使用系統 Noto CJK 與專案內附的 UTF-8 字元表。
# ============================================================

import glob
import os

TC_EXT_GLOB = "~/.local/share/ov/data/exts/v2/omni.kit.language.traditional_chinese-*"
SYSTEM_FONT_PATHS = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/msjh.ttc",                     # Windows：微軟正黑體
)
PROJECT_REGIONS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "isaac_cjk_chars.txt")


def chinese_font_args():
    for ext in sorted(glob.glob(os.path.expanduser(TC_EXT_GLOB)), reverse=True):   # 多個版本時用最新的
        font = os.path.join(ext, "data", "fonts", "NotoSansTC-SemiBold.ttf")
        regions = sorted(glob.glob(os.path.join(ext, "data", "regions", "TC_Big5_UTF8*.txt")))
        if os.path.isfile(font) and regions:
            # Big5 字元表沒有 ✓ 這類符號（字型裡有），專案的字元表也一起載入，面板才不會顯示成 ?
            if os.path.isfile(PROJECT_REGIONS):
                regions.append(PROJECT_REGIONS)
            return [
                f"--/app/font/customFontPath={font}",
                f"--/app/font/customRegionFiles=[{','.join(regions)}]",
                "--/app/font/overresolutionSize=66",   # 字很多，降低字型貼圖解析度才放得下
            ]
    # Kit's renderer tests use a plain UTF-8 character list for customRegionFiles.
    # Keep the bundled subset small enough for the font atlas at startup.
    for font in SYSTEM_FONT_PATHS:
        if os.path.isfile(font) and os.path.isfile(PROJECT_REGIONS):
            return [
                f"--/app/font/customFontPath={font}",
                f"--/app/font/customRegionFiles=[{PROJECT_REGIONS}]",
                "--/app/font/overresolutionSize=66",
            ]
    print("[字型] 找不到繁中文字型，面板中文可能顯示成 ???。"
          "請安裝系統 Noto CJK 字型，或在 Isaac Sim 的 Language 選繁體中文。")
    return []
