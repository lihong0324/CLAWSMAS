# ============================================================
# mm_class 通訊協定：手勢端 (gesture_controller.py) <-> Isaac Sim 端 (mm_isaac_arm_control.py)
#
# 傳輸：UDP + JSON（一個封包一則訊息），只用標準函式庫，Isaac Sim 端不需要額外安裝套件。
#   手勢端用同一個 socket 送指令、收遙測；Isaac 端回覆到「最後一個送指令來的位址」，
#   所以只需要開 Isaac 端一個埠 (CMD_PORT)。
#
# 指令（手勢端 -> Isaac，約 30 Hz）：
#   {"type": "cmd", "seq": 123, "t": 1712345678.9,
#    "jx": 0.0~±1,      右手 握拳：左(-) / 右(+)          「右」= 畫面右邊
#    "jy": 0.0~±1,      右手 握拳：後(-) / 前(+)          「前」= 遠離鏡頭（Isaac 端依視角換算）
#    "jz": 0.0~±1,      右手 食指：下降(-) / 上升(+)
#    "active": true,    右手握著（false 時 Isaac 端把手臂速度歸零）
#    "cam_orbit": ±1,   左手：視角往左(-) / 往右(+) 環繞（速度）
#    "cam_zoom": ±1,    左手：縮小(-) / 放大(+)（速度）
#    "paused": false,   手勢端按了暫停
#    "event": "home",   一次性事件："home" / "reset_game" / "reset_camera" / null
#    "event_id": 7,     事件編號；UDP 可能掉包，所以同一事件會重複帶在後續封包裡，
#                       Isaac 端用 event_id 判斷是否已經處理過
#    "sid": 12345}      手勢程式每次啟動隨機產生；換了 sid 代表手勢程式重開，事件編號重新計算
#
# 遙測（Isaac -> 手勢端，約 15 Hz）：
#   {"type": "telem", "tcp": [x, y, z], "target": [x, y, z],
#    "limit": [bx, by, bz],             目標點是否頂到工作空間邊界（各軸）
#    "ws_min": [...], "ws_max": [...],  工作空間範圍（HUD 小地圖用）
#    "yaw_deg": 135.0,                  搖桿「前」目前對應的世界方向（跟著視角轉，小地圖用）
#    "cam": {"azim": 0.0, "elev": 18.0, "dist": 1.6},   目前視角
#    "game": {"state": "ready|playing|over|off", "score": 3, "time_left": 42.1,
#             "coin": [x, y, z] | null}}
#
# 這份檔案 Isaac Sim 端「不 import」（Script Editor 貼上執行時 sys.path 不含本資料夾），
# 那邊的 CMD_PORT 等常數是複製一份，改埠號時兩邊都要改。
# ============================================================

import json
import time

CMD_HOST = "127.0.0.1"   # Isaac Sim 跑在別台電腦時改成那台的 IP
CMD_PORT = 50555

CMD_RATE_HZ = 30.0
WATCHDOG_SEC = 0.5       # Isaac 端超過這麼久沒收到指令就停住（參考值，實際以 Isaac 端設定為準）

EVENT_HOME = "home"
EVENT_RESET_GAME = "reset_game"
EVENT_RESET_CAMERA = "reset_camera"
EVENT_REPEAT_SEC = 0.5   # 事件在後續封包重複帶多久


def make_cmd(seq, jx, jy, jz, active, paused, event=None, event_id=0, sid=0, cam_orbit=0.0, cam_zoom=0.0):
    return {
        "type": "cmd", "seq": int(seq), "t": time.time(),
        "jx": float(jx), "jy": float(jy), "jz": float(jz),
        "active": bool(active), "paused": bool(paused),
        "cam_orbit": float(cam_orbit), "cam_zoom": float(cam_zoom),
        "event": event, "event_id": int(event_id), "sid": int(sid),
    }


def encode(msg):
    return json.dumps(msg, separators=(",", ":")).encode("utf-8")


def decode(data):
    """解析失敗回傳 None（收到雜訊封包不要讓迴圈崩潰）"""
    try:
        msg = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    return msg if isinstance(msg, dict) else None
