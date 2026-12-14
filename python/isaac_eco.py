# ============================================================
# 省電模式（launch_*.py 用）：筆電跑 Isaac Sim 太燙時，用比較少的顯卡算力畫同一個場景
#
#   python.sh python/mm_gripper/launch_mm_gripper.py --eco       或環境變數 MM_ECO=1（.sh / .bat / 測試面板都吃）
#
# 只改「怎麼畫」，不改物理：物理步長、夾取、計分都跟一般模式一樣（isaac_realtime.py 照樣補物理步）。
#   - 每秒最多畫 ECO_MAX_FPS 張（一般模式 30）
#   - Viewport 用 ECO_RESOLUTION_SCALE 倍的解析度算圖，再放大到視窗大小（畫面會比較糊）
#   - DLSS 效能模式，關掉反射 / 半透明 / 環境光遮蔽 / 間接光 / 動態模糊
# ============================================================

ECO_MAX_FPS = 20.0
ECO_RESOLUTION_SCALE = 0.5

ECO_RTX_SETTINGS = {
    "/rtx/post/dlss/execMode": 0,              # 0 = Performance
    "/rtx/reflections/enabled": False,
    "/rtx/translucency/enabled": False,
    "/rtx/ambientOcclusion/enabled": False,
    "/rtx/indirectDiffuse/enabled": False,
    "/rtx/post/motionblur/enabled": False,
}


def eco_requested(argv, environ):
    """--eco 或 MM_ECO=1 / true / yes / on 就開省電模式"""
    if "--eco" in argv:
        return True
    return str(environ.get("MM_ECO", "")).strip().lower() in ("1", "true", "yes", "on")


def apply_eco_render(settings=None, viewports=None):
    """套用省電的渲染設定；回傳改了幾個 Viewport 的解析度。

    settings / viewports 可以傳假的物件做離線測試；不傳就用 Isaac 的 carb.settings 和目前所有 Viewport。
    場景、儀表板都建好之後再呼叫（儀表板會另外開一個 Viewport）。
    """
    if settings is None:
        import carb.settings
        settings = carb.settings.get_settings()
    for path, value in ECO_RTX_SETTINGS.items():
        settings.set(path, value)

    if viewports is None:
        from omni.kit.widget.viewport import ViewportWidget
        viewports = [w.viewport_api for w in ViewportWidget.get_instances()]
    count = 0
    for api in viewports:
        try:
            api.resolution_scale = ECO_RESOLUTION_SCALE
            count += 1
        except Exception as e:                 # 已經關掉的 Viewport：略過，不要讓啟動失敗
            print(f"[省電] 略過一個 Viewport（{e}）")
    return count
