# ============================================================
# 遊戲音效：背景音樂、開始、夾取、得分、最後 10 秒倒數、結束
#
# 聲音全部用 numpy 合成（不用另外下載音檔、不用裝套件），第一次用時寫成 WAV 放在 ~/.cache/mm_gripper/sounds，
# 用 PipeWire 的 pw-play 播放（沒有就用 aplay；都沒有就不出聲，遊戲照常）。
# 背景音樂是 Jingle Bells 副歌（James Lord Pierpont 1857 年作曲，已是公有領域）的音樂盒 + 雪橇鈴編曲。
#
# GameCues 是純邏輯（看 Isaac 遙測決定這一幀要播哪些音效），可以離線測試；Sound 負責合成和播放。
# ============================================================

import math
import os
import shutil
import subprocess
import sys
import wave

import numpy as np

RATE = 32000
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "mm_gripper", "sounds")
SYNTH_VERSION = 1           # 改了合成方式就加一，舊的快取檔會重做
TICK_FROM_SEC = 10          # 剩這麼多秒開始每秒滴答


class GameCues:
    """看 Isaac 遙測的變化決定音效：夾到東西 = grab、分數增加 = score、一局開始 = start、
    最後 TICK_FROM_SEC 秒每秒 tick（最後 3 秒 tick_hi）、一局結束 = finish"""

    def __init__(self):
        self._attached = None
        self._score = None
        self._state = None
        self._left = None

    def update(self, telem):
        if not telem:
            self.__init__()
            return []
        game = telem.get("game") or {}
        cues = []
        attached = telem.get("attached") or game.get("held")
        if attached and attached != self._attached:
            cues.append("grab")
        score, state, left = game.get("score"), game.get("state"), game.get("time_left")
        if self._score is not None and score is not None and score > self._score:
            cues.append("score")
        if state == "playing" and self._state not in (None, "playing"):
            cues.append("start")
        if state == "playing" and left is not None and self._left is not None and 0 < left <= TICK_FROM_SEC \
                and math.ceil(left) < math.ceil(self._left):
            cues.append("tick_hi" if left <= 3 else "tick")
        if state == "finished" and self._state == "playing":
            cues.append("finish")
        self._attached, self._score, self._state = attached, score, state
        self._left = left if state == "playing" else None
        return cues


# ---- 合成 ----
def _t(sec):
    return np.arange(int(sec * RATE)) / RATE


def _env(n, attack=0.005, release=0.08, sustain_sec=None):
    """attack / 指數衰減的音量包絡（音樂盒、鈴聲的感覺）"""
    t = np.arange(n) / RATE
    env = np.minimum(t / max(attack, 1e-4), 1.0)
    tau = release if sustain_sec is None else sustain_sec
    return env * np.exp(-t / max(tau, 1e-4))


def _midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def _bell(freq, sec, decay=0.35, bright=0.35):
    """音樂盒 / 鐘聲：基音 + 一點高次泛音，快速起音、慢慢衰減"""
    t = _t(sec)
    wave_ = np.sin(2 * np.pi * freq * t) + bright * np.sin(2 * np.pi * 2 * freq * t) \
        + 0.12 * np.sin(2 * np.pi * 3.01 * freq * t)
    return wave_ * _env(len(t), 0.004, sustain_sec=decay)


def _bass(freq, sec):
    t = _t(sec)
    tri = 2 / np.pi * np.arcsin(np.sin(2 * np.pi * freq * t))
    return tri * _env(len(t), 0.01, sustain_sec=0.25)


def _jingle(sec, rng):
    """雪橇鈴：高頻雜訊、很快衰減"""
    n = int(sec * RATE)
    noise = rng.standard_normal(n)
    noise = np.diff(noise, prepend=0.0)            # 去掉低頻，只留沙沙的高頻
    t = np.arange(n) / RATE
    shimmer = 1 + 0.5 * np.sin(2 * np.pi * 37 * t)
    return noise * shimmer * np.exp(-t / 0.045)


def _mix(total_sec, parts):
    """parts: [(開始秒數, 波形, 音量), ...] 疊在一起"""
    out = np.zeros(int(total_sec * RATE) + RATE // 10)
    for start, w, gain in parts:
        i = int(start * RATE)
        w = w[:len(out) - i]
        out[i:i + len(w)] += gain * w
    return out


# Jingle Bells 副歌（G 大調）：(MIDI 音高, 拍數)。160 BPM，每小節 4 拍
_G, _A, _B, _C, _D = 67, 69, 71, 72, 74
_LINE_A = [(_B, 1), (_B, 1), (_B, 2), (_B, 1), (_B, 1), (_B, 2), (_B, 1), (_D, 1), (_G, 1.5), (_A, 0.5), (_B, 4)]
_MELODY = (_LINE_A
           + [(_C, 1), (_C, 1), (_C, 1.5), (_C, 0.5), (_C, 1), (_B, 1), (_B, 1), (_B, 0.5), (_B, 0.5),
              (_B, 1), (_A, 1), (_A, 1), (_B, 1), (_A, 2), (_D, 2)]
           + _LINE_A
           + [(_C, 1), (_C, 1), (_C, 1.5), (_C, 0.5), (_C, 1), (_B, 1), (_B, 1), (_B, 0.5), (_B, 0.5),
              (_D, 1), (_D, 1), (_C, 1), (_A, 1), (_G, 4)])
_BASS_ROOTS = [43, 43, 43, 43, 48, 43, 45, 50, 43, 43, 43, 43, 48, 43, 50, 43]   # 每小節的根音（G2 / C3 / A2 / D3）


def music_loop(bpm=160):
    beat = 60.0 / bpm
    bars = len(_BASS_ROOTS)
    total = bars * 4 * beat
    rng = np.random.default_rng(7)
    parts, t = [], 0.0
    for note, beats in _MELODY:
        parts.append((t, _bell(_midi(note + 12), min(beats * beat + 0.3, 1.6), decay=0.45), 0.30))
        parts.append((t, _bell(_midi(note), min(beats * beat, 1.2), decay=0.3, bright=0.1), 0.18))
        t += beats * beat
    for bar, root in enumerate(_BASS_ROOTS):
        for k, interval in enumerate((0, 7, 0, 7)):               # 根音 / 五度交替
            parts.append((bar * 4 * beat + k * beat, _bass(_midi(root + interval), beat), 0.32))
    for k in range(bars * 8):                                      # 雪橇鈴：每半拍，正拍比較大聲
        parts.append((k * beat / 2, _jingle(0.12, rng), 0.10 if k % 2 == 0 else 0.05))
    out = _mix(total, parts)[:int(total * RATE)]
    fade = int(0.01 * RATE)                                        # 頭尾淡入淡出，循環接起來不會爆音
    out[:fade] *= np.linspace(0, 1, fade)
    out[-fade:] *= np.linspace(1, 0, fade)
    return out


def effect(name):
    if name == "grab":                                             # 「啵」：往上滑的短音
        t = _t(0.14)
        f = 520 + 900 * t / 0.14
        return np.sin(2 * np.pi * np.cumsum(f) / RATE) * _env(len(t), 0.003, sustain_sec=0.05)
    if name == "score":                                            # 叮叮叮叮：大三和弦往上琶音
        return _mix(0.9, [(k * 0.07, _bell(_midi(m), 0.8, decay=0.25), 0.5) for k, m in enumerate((84, 88, 91, 96))])
    if name == "start":
        return _mix(0.7, [(0.0, _bell(_midi(79), 0.4, 0.15), 0.6), (0.18, _bell(_midi(86), 0.6, 0.3), 0.7)])
    if name in ("tick", "tick_hi"):                                # 木魚
        t = _t(0.08)
        f = 1400 if name == "tick_hi" else 1000
        return np.sin(2 * np.pi * f * t) * _env(len(t), 0.001, sustain_sec=0.02)
    if name == "finish":                                           # 結束號角：G C E G 往上，最後一個拉長
        notes = [(0.0, 67), (0.16, 72), (0.32, 76), (0.48, 79)]
        parts = [(t0, _bell(_midi(m), 1.6 if k == 3 else 0.5, decay=0.6 if k == 3 else 0.2), 0.45)
                 for k, (t0, m) in enumerate(notes)]
        parts += [(0.48, _bell(_midi(m), 1.6, decay=0.6, bright=0.1), 0.25) for m in (72, 76)]
        return _mix(2.2, parts)
    raise KeyError(name)


EFFECTS = ("grab", "score", "start", "tick", "tick_hi", "finish")


def _write_wav(path, samples, volume):
    peak = float(np.max(np.abs(samples))) or 1.0
    data = np.clip(samples / peak * volume, -1, 1)
    pcm = (data * 32767).astype("<i2")
    tmp = path + ".part"
    with wave.open(tmp, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(pcm.tobytes())
    os.replace(tmp, path)


def build_sounds(cache_dir=CACHE_DIR, music_volume=0.35, effect_volume=0.8):
    """合成全部音效（已經有就不重做），回傳 {名稱: wav 路徑}"""
    os.makedirs(cache_dir, exist_ok=True)
    paths = {}
    for name in ("music",) + EFFECTS:
        path = os.path.join(cache_dir, f"{name}_v{SYNTH_VERSION}.wav")
        if not os.path.isfile(path):
            if name == "music":
                _write_wav(path, music_loop(), music_volume)
            else:
                _write_wav(path, effect(name), effect_volume)
        paths[name] = path
    return paths


# ---- 播放 ----
_WIN_PLAY = ["powershell", "-NoProfile", "-NonInteractive", "-Command"]   # Windows：一個音效一個程序，跟 pw-play 一樣可以 poll / terminate


def _command(cmd, path):
    if cmd is _WIN_PLAY:
        quoted = "'" + path.replace("'", "''") + "'"
        return cmd + [f"(New-Object System.Media.SoundPlayer {quoted}).PlaySync()"]
    return cmd + [path]


def _player():
    if sys.platform == "win32":
        return _WIN_PLAY if shutil.which("powershell") else None
    for cmd in (["pw-play", "--media-role", "Game"], ["aplay", "-q"]):
        if shutil.which(cmd[0]):
            return cmd
    return None


class Sound:
    """music(True/False) 開關背景音樂（每一圈呼叫 poll() 讓它循環）；play(名稱) 播音效。播不出來時安靜地什麼都不做"""

    def __init__(self, enabled=True, cache_dir=CACHE_DIR):
        self._cmd = _player() if enabled else None
        self._paths = {}
        self._music = None
        self._music_on = False
        self._fx = []
        if self._cmd is None:
            if enabled:
                print("[音效] 找不到 pw-play / aplay / powershell，不播放聲音")
            return
        try:
            self._paths = build_sounds(cache_dir)
        except OSError as e:
            print(f"[音效] 音效檔產生失敗（{e}），不播放聲音")
            self._cmd = None
            return
        print(f"[音效] 用 {self._cmd[0]} 播放（--no-sound 關閉）")

    @property
    def enabled(self):
        return self._cmd is not None

    def _spawn(self, name):
        try:
            return subprocess.Popen(_command(self._cmd, self._paths[name]), stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError:
            return None

    def play(self, name):
        if not self.enabled or name not in self._paths:
            return
        self._fx = [p for p in self._fx if p.poll() is None]
        if len(self._fx) < 6:                                      # 同時最多 6 個，避免卡住時越疊越多
            p = self._spawn(name)
            if p is not None:
                self._fx.append(p)

    def music(self, on):
        self._music_on = bool(on) and self.enabled
        if not self._music_on and self._music is not None:
            self._stop(self._music)
            self._music = None
        self.poll()

    def poll(self):
        """背景音樂播完了就從頭再播（循環）"""
        if self._music_on and (self._music is None or self._music.poll() is not None):
            self._music = self._spawn("music")

    @staticmethod
    def _stop(p):
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                p.kill()

    def close(self):
        self._music_on = False
        for p in self._fx + ([self._music] if self._music else []):
            self._stop(p)
        self._fx, self._music = [], None
