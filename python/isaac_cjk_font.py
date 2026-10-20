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
# 注意 Big5 字元表沒有 emoji，面板文字裡的 ⚠️ 之類還是會顯示成 ?。
# ============================================================

import glob
import os

TC_EXT_GLOB = "~/.local/share/ov/data/exts/v2/omni.kit.language.traditional_chinese-*"


def chinese_font_args():
    for ext in sorted(glob.glob(os.path.expanduser(TC_EXT_GLOB)), reverse=True):   # 多個版本時用最新的
        font = os.path.join(ext, "data", "fonts", "NotoSansTC-SemiBold.ttf")
        regions = sorted(glob.glob(os.path.join(ext, "data", "regions", "TC_Big5_UTF8*.txt")))
        if os.path.isfile(font) and regions:
            return [
                f"--/app/font/customFontPath={font}",
                f"--/app/font/customRegionFiles=[{','.join(regions)}]",
                "--/app/font/overresolutionSize=66",   # 字很多，降低字型貼圖解析度才放得下
            ]
    print("[字型] ⚠️ 找不到 omni.kit.language.traditional_chinese，面板中文會顯示成 ???。"
          "用 isaac-sim.sh 開一次 Isaac Sim，Edit > Preferences > Language 選繁體中文即可安裝。")
    return []
