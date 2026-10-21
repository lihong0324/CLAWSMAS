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


def in_basket(p, size_z, goal, table_z):
    """物體中心在籃子內側，而且底部低於籃子口（夾著停在籃子正上方不算）"""
    inside = np.all(np.abs(np.asarray(p[:2], dtype=float) - goal["center"]) < goal["half"])
    return bool(inside and p[2] - size_z / 2 < table_z + goal.get("height", 0.0) + 0.01)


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
