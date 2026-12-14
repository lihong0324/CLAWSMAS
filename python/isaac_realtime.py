# ============================================================
# 讓 Isaac Sim 的模擬跟上真實時間（launch_*.py 的主迴圈用）
#
# python.sh 啟動時每次 app.update 只推進一步物理（1/60 秒），但算一張圖要 ~25 ms（RTX 3060，path tracing），
# 模擬只有真實時間的 0.57 倍，手臂所有動作都慢半拍（headless 實測，指令到手臂移動一半要 368 ms）。
# 這裡在每次 app.update 前，模擬落後多少就先補幾步只算物理、不算圖的步（world.step(render=False)），
# 物理步長不變，夾爪 / 接觸的穩定性不受影響（實測補完是 1.00 倍，同樣的指令縮到 234 ms）。
# 執行中改 World 的 rendering_dt 也能多跑幾步，但會讓 robot 的 physics view 失效，所以不用那個方法。
#
# max_fps：反過來，顯卡很快時每秒最多畫幾張（預設不限）。不限的話顯卡會一直滿載（筆電很燙）；
# 物理步長是 1/60 秒，限 60 張剛好一張一步，算圖跟不上時上面的補步照樣會補。
# ============================================================

import time

import omni.timeline


class RealtimeStepper:
    def __init__(self, world, max_catchup=3, max_fps=None):
        """max_catchup：每張圖最多多補幾步（3 步 = 算圖慢到 ~65 ms 一張都還跟得上）
        max_fps：每秒最多畫幾張；None / 0 = 不限"""
        self.world = world
        self.frame_dt = 1.0 / max_fps if max_fps else None
        self._next_frame = None
        self.dt = world.get_physics_dt() if world is not None else None
        self.max_catchup = max_catchup
        self.timeline = omni.timeline.get_timeline_interface()
        self._debt, self._last = 0.0, None          # 模擬落後真實時間多少 (s)

    def update(self, app):
        now = time.perf_counter()
        if self.frame_dt:
            if self._next_frame is not None and now < self._next_frame:
                time.sleep(self._next_frame - now)          # 顯卡太快：等到下一張該畫的時間
                now = time.perf_counter()
            self._next_frame = max((self._next_frame or now) + self.frame_dt, now)
        if self.dt and self.timeline.is_playing():
            if self._last is not None:
                self._debt += now - self._last - self.dt     # 下面的 app.update 自己會推一步
            n = 0
            while self._debt >= self.dt and n < self.max_catchup:
                self.world.step(render=False)
                self._debt -= self.dt
                n += 1
            self._debt = min(max(self._debt, -self.dt), self.dt)   # 卡很久（拖動視窗等）不要事後一口氣補回來
        self._last = now
        app.update()
