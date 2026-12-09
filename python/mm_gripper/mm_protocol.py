# ============================================================
# mm_gripper 通訊協定：手勢端 (gesture_controller.py) <-> Isaac Sim 端 (mm_gripper_isaac_control.py)
#
# 傳輸：UDP + JSON（一個封包一則訊息），只用標準函式庫，Isaac Sim 端不需要額外安裝套件。
#   手勢端用同一個 socket 送指令、收遙測；Isaac 端回覆到「最後一個送指令來的位址」。
#   埠號跟 mm_class (50555) 錯開，兩個版本的程式不會互相收到對方的封包。
#
# 指令（手勢端 -> Isaac，約 30 Hz）：
#   {"type": "cmd", "seq": 123, "t": 1712345678.9, "sid": 12345,
#    "clutch": true,          左手握拳 且 右手在畫面裡 = 手臂跟著右手走
#    "clutch_id": 4,          每次「重新握住」+1。Isaac 端看到新的 clutch_id 只記錄起點、不移動，
#                             所以放開離合、手移回中間再握，手臂不會跳
#    "hand": [r, u, f],       右手相對「握住那一刻」的位移 (m，已乘上增益)：
#                             r = 右(+)  u = 上(+)  f = 前(+，手往鏡頭推 = 手臂往畫面裡走)
#                             送的是「從握住起算的總位移」不是增量：UDP 掉包不會累積誤差
#    "grip": {"A": [t2, t3], "B": [t2, t3], "C": [t2, t3]} | null
#                             每一爪 根部(_2) / 末節(_3) 的彎曲度 0(張開)~1(彎到底)
#                             A = 食指、B = 中指、C = 大拇指（手指通道；實際控制哪一爪見 Isaac 端的
#                             MY_JAW_JOINTS：食指 = B 爪、中指 = A 爪）；null = 沒有新資料，Isaac 端維持原姿態
#                             （A/B 爪的張開角度固定在三指 120° 對稱，由 Isaac 端設定，不經過協定）
#    "grasp": 0.6,            食指 + 中指實際彎了多少（0~1，不套夾爪曲線），Isaac 端用來判斷「握拳 = 夾住」；
#                             夾爪曲線只改變手指看起來怎麼動，不改變多用力握才夾得住。沒有這個欄位 = 用 grip 判斷
#    "vel": [r, u, f] | 省略, 搖桿模式：手臂速度 (m/s，同 hand 的方向)。Isaac 端每一步照（平滑過的）速度連續移動，
#                             封包之間也不會停頓，比用 hand 的差分順；沒有這個欄位（位置模式 / 舊版）= 用 hand
#    "cam_orbit": ±1, "cam_zoom": ±1,   左手比食指：環繞 / 放大縮小（速度）
#    "paused": false,
#    "params": {"assist_radius": 0.09, ...} | 省略    專業模式調整的 Isaac 端參數（每個封包都帶，掉包也沒關係）
#    "tutorial": {"index": 3, "total": 8, "title": "...", "hint": "...", "done": false} | 省略
#                             新手教學目前這一步（同手勢端畫面的教學框），Isaac 的螢幕 1 也顯示；沒在教學 = 省略
#    "stage": "calib" | "tutorial" | "ready" | "play" | "result" | 省略
#                             手勢端的遊戲流程（ready = 「準備好了！」等空白鍵，螢幕 1 也顯示）
#    "event": "home" | "reset_game" | "start_game" | "reset_camera" | "dance_start" | "write_start" | "dance_stop" | null,
#                             reset_game = 分數歸零 + 物體放回桌上；dance_start / write_start / dance_stop = 試跳舞 / 試寫字 / 停止（專業模式）
#    "event_id": 7}           UDP 可能掉包，同一事件會在後續封包重複帶 EVENT_REPEAT_SEC 秒，用 event_id 去重
#
# 遙測（Isaac -> 手勢端，約 15 Hz）：
#   {"type": "telem", "tcp": [x, y, z], "target": [x, y, z], "limit": [bx, by, bz],
#    "ws_min": [...], "ws_max": [...], "yaw_deg": 135.0,
#    "cam": {"azim": 0.0, "elev": 18.0, "dist": 1.6},
#    "grip_meas": {"A": 0.3, "B": 0.3, "C": 0.2},   夾爪實際彎曲度（根部關節，0~1）
#    "grab_ready": "cube" | null,   夾爪已經套在這個物體上，握拳就能夾
#    "grab_above": "cube" | null,   對準了但還懸在物體上方（不能夾，要再往下）
#    "attached": "cube" | null, "assist_block": false,   沒夾好被放掉 -> 手張開再夾一次
#    "homing": false,          回原位中
#    "dance": null | {"t": 5.2, "test": false, "style": "dance" | "write"},   手臂在表演：跳了幾秒、是不是試跳
#             （false = 一局結束後自己跳的）；寫字時另外有 "text": "Miis Lab", "letter": 2, "done": false, "progress": 0.4
#    "params": {...}, "param_defaults": {...},      Isaac 端可調參數目前的值 / 預設值
#    "game": {"state": "practice|playing|finished|off", "score": 2, "total": 3,   score = 目前在籃子裡的件數
#             "elapsed": 42.1, "duration": 60.0, "time_left": 17.9,              practice 不計時
#             "result": null | {"reason": "time|all", "score": 2, "total": 3, "time_used": 60.0},
#             "scored": ["cube", "bar"], "held": "cube" | null,
#             "goal": [x, y, half], "goal_color": [r, g, b],  # 可選：場景主題的籃子色（0~1）
#             "table": [[xmin, ymin], [xmax, ymax]], "table_z": 0.12,
#             "objects": [{"name": "cube", "pos": [x, y, z]}, ...]}}
#
# 這份檔案 Isaac Sim 端「不 import」（Script Editor 貼上執行時 sys.path 不含本資料夾），
# 那邊的 MY_CMD_PORT 等常數是複製一份，改埠號時兩邊都要改。
# ============================================================

import json
import time

CMD_HOST = "127.0.0.1"   # Isaac Sim 跑在別台電腦時改成那台的 IP
CMD_PORT = 50566

CMD_RATE_HZ = 30.0
WATCHDOG_SEC = 0.5       # Isaac 端超過這麼久沒收到指令就停住（參考值，實際以 Isaac 端設定為準）

FINGERS = ("A", "B", "C")
EVENT_HOME = "home"
EVENT_RESET_GAME = "reset_game"         # 物體歸位、分數歸零，練習（不計時）
EVENT_START_GAME = "start_game"         # 物體歸位、分數歸零，開始一局（計時）
EVENT_RESET_CAMERA = "reset_camera"
EVENT_DANCE_START = "dance_start"       # 專業模式「手臂跳舞」頁：試跳舞（不用等一局結束）
EVENT_WRITE_START = "write_start"       # 試寫字（手臂寫 Miis Lab / CLAWSMAS，寫完筆跡慢慢消失）
EVENT_DANCE_STOP = "dance_stop"         # 停止試跳 / 試寫、回原位
EVENT_REPEAT_SEC = 0.5


def _r(v, n=4):
    return round(float(v), n)


def make_cmd(seq, sid, clutch, clutch_id, hand, grip, cam_orbit=0.0, cam_zoom=0.0,
             paused=False, event=None, event_id=0, params=None, grasp=None, vel=None, tutorial=None,
             stage=None):
    msg = {
        "type": "cmd", "seq": int(seq), "t": time.time(), "sid": int(sid),
        "clutch": bool(clutch), "clutch_id": int(clutch_id),
        "hand": [_r(v) for v in hand],
        "grip": None if grip is None else {f: [_r(grip[f][0], 3), _r(grip[f][1], 3)] for f in FINGERS},
        "cam_orbit": _r(cam_orbit, 3), "cam_zoom": _r(cam_zoom, 3),
        "paused": bool(paused), "event": event, "event_id": int(event_id),
    }
    if params:
        msg["params"] = {k: _r(v) for k, v in params.items()}
    if vel is not None and clutch:
        msg["vel"] = [_r(v) for v in vel]
    if grasp is not None and grip is not None:
        msg["grasp"] = _r(grasp, 3)
    if tutorial:
        msg["tutorial"] = {"index": int(tutorial["index"]), "total": int(tutorial["total"]),
                           "title": str(tutorial["title"]), "hint": str(tutorial["hint"]),
                           "done": bool(tutorial.get("done"))}
    if stage:
        msg["stage"] = str(stage)
    return msg


def encode(msg):
    return json.dumps(msg, separators=(",", ":")).encode("utf-8")


def decode(data):
    """解析失敗回傳 None（收到雜訊封包不要讓迴圈崩潰）"""
    try:
        msg = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    return msg if isinstance(msg, dict) else None
