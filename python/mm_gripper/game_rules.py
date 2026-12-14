# ============================================================
# Isaac 端的遊戲 / 夾取規則（純邏輯，只用 numpy，不碰 Isaac Sim）
#
# mm_gripper_isaac_control.py import 這個檔案；tests/test_mm_gripper_rules.py 直接測，不用開 Isaac。
#   籃子：物體算不算放進去、重新出現的位置會不會壓到籃子
#   靠近減速：夾爪指尖離物體 / 桌面越近，手臂跟手的比例越小（只在「往障礙物靠近」時減速，離開時全速）
#   物體外框：夾爪對準（可以夾）的物體、夾著的物體各畫一種顏色的外框
# ============================================================

import numpy as np

# ---- 籃子 ----


def in_basket(p, goal):
    """物體中心在籃子內側的正上方（任何高度都算：疊了好幾層、斜靠著牆都算；夾著的、還在動的由呼叫端排除）。
    牆外都不算：掉下桌子（就算是掉在籃子旁邊）不算分"""
    d = np.abs(np.asarray(p[:2], dtype=float) - goal["center"])
    return bool(np.all(d < goal["half"]))


def near_basket(xy, r, goal, margin=0.01):
    """半徑 r 的物體放在 xy 會不會壓到籃子（含牆）"""
    reach = goal["half"] + goal.get("wall", 0.0) + r + margin
    return bool(np.all(np.abs(np.asarray(xy, dtype=float) - goal["center"]) < reach))


# ---- 靠近減速 ----


def footprint_radius(obj):
    """物體從上面看的外接圓半徑（方塊 / 長條用對角線，圓柱用半徑）"""
    size = obj["size"]
    return size[0] / 2 if obj.get("shape") == "cylinder" else float(np.linalg.norm(size[:2])) / 2


def clearance(tcp, tip_below, finger_r, obstacles, table_z):
    """張開的夾爪（指尖在 TCP 下方 tip_below、圍成半徑 finger_r 的圓）離最近障礙物多遠 (m)
    obstacles：[(中心 xy, 外接圓半徑, 頂面 z), ...]。負的 = 已經套進去 / 貼在旁邊"""
    tip_z = tcp[2] - tip_below
    best = tip_z - table_z
    for xy, r, top in obstacles:
        h = float(np.linalg.norm(np.asarray(tcp[:2], dtype=float) - xy)) - r - finger_r   # 水平：指尖圓到物體邊
        v = tip_z - top                                                                     # 垂直：指尖到頂面
        d = float(np.hypot(max(h, 0.0), max(v, 0.0))) if (h > 0 or v > 0) else max(h, v)
        best = min(best, d)
    return best


def approach_scale(d_now, d_next, near, far, min_scale):
    """往障礙物靠近（d_next < d_now）時的速度比例：far 以外 1、near 以內 min_scale，中間線性；離開時一律 1"""
    if d_next >= d_now:
        return 1.0
    t = float(np.clip((d_next - near) / max(far - near, 1e-6), 0.0, 1.0))
    return min_scale + (1.0 - min_scale) * t


# ---- 物體外框 ----


def outline_states(n, attached, ready):
    """每個物體要畫哪一種外框：attached = 夾著的物體索引、ready = 夾爪對準（可以夾）的物體索引（沒有就 None）
    回傳 ["idle" / "ready" / "held", ...]：夾著的優先"""
    return ["held" if i == attached else ("ready" if i == ready else "idle") for i in range(n)]


# ---- 一局遊戲 ----
# practice：練習（校正 / 教學 / 等開始），會計分、不計時；playing：計時中；finished：時間到或全部放進籃子，結果凍結
GAME_PRACTICE, GAME_PLAYING, GAME_FINISHED = "practice", "playing", "finished"


def new_game(state=GAME_PRACTICE, duration=60.0):
    """scored = 目前在籃子裡的物體索引（放進去的不會重置，拿出來就不算）；timers = 每個物體目前狀態持續多久；
    still = 每個物體「位置沒變」多久（still_time）"""
    return {"state": state, "duration": float(duration), "elapsed": 0.0, "scored": set(), "timers": {},
            "still": {}, "result": None}


def still_time(still, i, p, dt, tol=0.003):
    """物體 i 的位置連續多久沒有移動超過 tol (m)，回傳秒數。
    物理引擎回報的速度不一定可靠：物體卡進籃子底 / 牆裡一點點時，位置完全不動，速度卻一直報 0.4 m/s，
    只看速度的話永遠不算靜止、放進籃子也不得分（headless 實測）。"""
    p = np.asarray(p, dtype=float)
    a = still.get(i)
    if a is None or np.linalg.norm(p - a[0]) > tol:
        still[i] = (p.copy(), 0.0)
        return 0.0
    still[i] = (a[0], a[1] + dt)
    return still[i][1]


def update_basket(game, i, settled_in, inside, dt, settle_sec, leave_sec):
    """物體 i 放進 / 拿出籃子。settled_in：在籃子裡、靜止、已經鬆手；inside：位置還在籃子裡（被夾著、還在晃也算）。
    放進去要連續 settle_sec 秒、拿出來要連續 leave_sec 秒才算。回傳 "in" / "out" / None"""
    scored, timers = game["scored"], game["timers"]
    if i in scored:
        timers[i] = 0.0 if inside else timers.get(i, 0.0) + dt
        if timers[i] >= leave_sec:
            scored.discard(i)
            timers[i] = 0.0
            return "out"
        return None
    timers[i] = timers.get(i, 0.0) + dt if settled_in else 0.0
    if timers[i] >= settle_sec:
        scored.add(i)
        timers[i] = 0.0
        return "in"
    return None


def round_step(game, dt, total):
    """計時中累加時間；全部放進籃子（"all"）或時間到（"time"）就結束、記下結果。回傳剛結束的原因或 None"""
    if game["state"] != GAME_PLAYING:
        return None
    game["elapsed"] = min(game["elapsed"] + dt, game["duration"])
    if len(game["scored"]) >= total:
        reason = "all"
    elif game["elapsed"] >= game["duration"]:
        reason = "time"
    else:
        return None
    game["state"] = GAME_FINISHED
    game["result"] = {"reason": reason, "score": len(game["scored"]), "total": int(total),
                      "time_used": round(game["elapsed"], 1)}
    return reason


# ---- 一局結束：手臂跳舞 ----
DANCE_LOOP_SEC = 16.0
DANCE_SWAY = 0.16           # 左右擺幅 (m)
DANCE_ROCK = 0.07           # 前後擺幅 (m)
DANCE_BOB = 0.05            # 點頭（往上）高度 (m)
DANCE_TWIST_DEG = 40.0      # 手腕左右扭的角度
DANCE_CLAP = 0.6            # 夾爪拍手合到多緊（0~1）
# 每段 DANCE_LOOP_SEC / 2 秒：(名稱, 說明)
DANCE_MOVES = (("搖擺拍手", "左右搖、前後晃、點頭，夾爪跟著開合"),
               ("畫 8 字", "手張開在空中畫兩次 8 字，手腕跟著扭"))


def dance_pose(t):
    """一局結束後手臂跳舞的第 t 秒：(相對舞台中心的位移 [x, y, z] m, 手腕繞垂直軸轉角 °, 夾爪 0~1)。
    16 秒一輪：前 8 秒左右搖擺、每秒前後晃 + 往上點一下、夾爪跟著拍手；後 8 秒手張開畫兩次 8 字、手腕跟著扭。
    t = 0 時全部是 0（從原位平順地開始），兩段交接時位置、速度都接得上，不會突然頓一下"""
    t = float(t) % DANCE_LOOP_SEC
    if t < DANCE_LOOP_SEC / 2:
        w = np.pi * t
        off = np.array([DANCE_ROCK * np.sin(w), DANCE_SWAY * np.sin(w / 2), DANCE_BOB * np.sin(w) ** 2])
        return off, DANCE_TWIST_DEG * float(np.sin(w / 2)), DANCE_CLAP * float(np.sin(w) ** 2)
    th = np.pi * (t - DANCE_LOOP_SEC / 2) / 2           # 4 秒畫一個 8 字
    off = np.array([DANCE_ROCK * np.sin(2 * th), DANCE_SWAY * np.sin(th), DANCE_BOB * 0.8 * np.sin(th) ** 2])
    return off, DANCE_TWIST_DEG * float(np.sin(th)), 0.0


def dance_move(t):
    """跳到第 t 秒是哪一段舞步：(段的索引, 這一段跳了幾秒)"""
    t = float(t) % DANCE_LOOP_SEC
    seg = DANCE_LOOP_SEC / len(DANCE_MOVES)
    i = min(int(t // seg), len(DANCE_MOVES) - 1)
    return i, t - i * seg


def smoothstep(x):
    x = min(max(float(x), 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


# ---- 同時只聽一個手勢程式 ----

OWNER_TIMEOUT_SEC = 1.0       # 正在控制的手勢程式這麼久沒送指令（關掉了）= 換別的程式控制


def accept_sender(owner, sid, now, timeout=OWNER_TIMEOUT_SEC):
    """不小心開了兩個手勢程式（例如上一次的沒關）時，兩邊的指令輪流蓋掉對方：
    「準備好了！」卡片一閃一閃、在 Isaac 視窗按的空白鍵轉給停在「準備好了」的那個 → 沒校正就開始一局。
    規則：新開的程式接手控制（最新的那個才是玩家眼前的），之前的程式被忽略；
    正在控制的程式 timeout 秒沒送指令（關掉了）才讓舊的接回去。
    owner = {"sid", "t", "retired"}（呼叫端保存，初始 {}）。回傳 (接受?, 是不是換人)"""
    cur = owner.get("sid")
    retired = owner.setdefault("retired", [])
    if sid == cur:
        owner["t"] = now
        return True, False
    alive = cur is not None and now - owner.get("t", -1e9) <= timeout
    if alive and sid in retired:
        return False, False
    if cur is not None:
        if cur in retired:
            retired.remove(cur)
        retired.append(cur)
        del retired[:-32]
    if sid in retired:
        retired.remove(sid)
    owner["sid"], owner["t"] = sid, now
    return True, True
