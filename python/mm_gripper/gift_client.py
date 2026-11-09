"""Gesture-side link to gift_server.py: QR code, status text, and the Isaac hand-off queue.

``GiftQueue`` is pure logic (tested offline): it turns server events and local
restore requests into numbered ``gift`` commands that ride inside the UDP cmd
packets, keeps resending the head of the queue until Isaac's telemetry
acknowledges it (``gift_ack``), and reports server events as done.

``GiftClient`` adds the HTTP polling thread (standard library only) and renders
the QR code with OpenCV; without a reachable server it degrades to "未啟動" text
while local restores still work.
"""

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

POLL_SEC = 1.0
OFFLINE_SEC = 4.0


class GiftQueue:
    def __init__(self):
        self.next_id = 1
        self.pending = []           # [{"id", "op", "target", "url", "label", "fit", "job", "seq"}]
        self.sent = {}              # id -> gift dict (awaiting ack)
        self.ack = 0                # highest id Isaac has processed
        self.done_seqs = []         # [(server seq, ok, error)] confirmed by Isaac, to report with /done

    def _push(self, gift):
        gift = dict(gift, id=self.next_id)
        self.next_id += 1
        self.pending.append(gift)
        return gift["id"]

    def add_event(self, event):
        """A server event (apply/restore). Returns the local gift id."""
        known = {g.get("seq") for g in self.pending} | {g.get("seq") for g in self.sent.values()}
        if event.get("seq") in known:
            return None
        gift = {"op": event["op"], "target": event.get("target"), "seq": event.get("seq"), "job": event.get("job")}
        if event["op"] == "apply":
            gift.update(url=event["url"], label=event.get("label") or "小朋友的禮物", fit=event.get("fit", "uniform"))
        return self._push(gift)

    def restore(self, target=None):
        """Local restore (dashboard button / key): no server round trip needed."""
        return self._push({"op": "restore", "target": target, "seq": None, "job": None})

    def current(self):
        """The gift dict to put in the next cmd packet, or None."""
        if not self.pending:
            return None
        gift = self.pending[0]
        self.sent[gift["id"]] = gift
        return {k: v for k, v in gift.items() if k in ("id", "op", "target", "url", "label", "fit", "job")}

    def acknowledge(self, ack, last=None):
        """Isaac's telemetry gift_ack (+ gift_last); returns [(seq, ok, error)] that just completed."""
        try:
            ack = int(ack)
        except (TypeError, ValueError):
            return []
        if ack < self.ack:
            self.ack = ack              # Isaac restarted with a fresh counter: pending gifts get resent
        if ack <= self.ack:
            return []
        self.ack = ack
        finished = []
        for gift in list(self.pending):
            if gift["id"] <= ack:
                self.pending.remove(gift)
                self.sent.pop(gift["id"], None)
                ok, error = True, None
                if isinstance(last, dict) and last.get("id") == gift["id"]:
                    ok, error = bool(last.get("ok", True)), last.get("error")
                if gift.get("seq") is not None:
                    finished.append((gift["seq"], ok, error))
        self.done_seqs.extend(finished)
        return finished

    def reset_isaac(self):
        """Isaac restarted (new telemetry session): resend whatever is still pending."""
        self.ack = 0


class GiftClient:
    """Polls the server in a thread and owns a GiftQueue; thread-safe for the main loop."""

    def __init__(self, server_url=None, poll_sec=POLL_SEC):
        self.server_url = server_url.rstrip("/") if server_url else None
        self.poll_sec = poll_sec
        self.queue = GiftQueue()
        self.lock = threading.Lock()
        self.info = None
        self.info_t = -1e9
        self.since = 0
        self.boot = None
        self.error = None
        self._qr_url = None
        self._qr = None
        self._stop = False
        self.local_status = None                       # ("text", until) from local actions
        if self.server_url:
            threading.Thread(target=self._poll, daemon=True).start()

    # ---- polling thread
    def _request(self, path, data=None):
        req = urllib.request.Request(self.server_url + path, data=data, method="POST" if data is not None else "GET")
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            return json.loads(resp.read())

    def _poll(self):
        while not self._stop:
            try:
                info = self._request("/api/info")
                events = self._request(f"/api/events?since={self.since}")
                with self.lock:
                    self.info, self.info_t, self.error = info, time.monotonic(), None
                    if events.get("boot") != self.boot:            # server restarted: its seqs start over
                        self.boot, self.since = events.get("boot"), 0
                    for event in events.get("events", []):
                        self.queue.add_event(event)
                        self.since = max(self.since, int(event["seq"]))
                    done = list(self.queue.done_seqs)
                    self.queue.done_seqs.clear()
                for seq, ok, error in done:
                    try:
                        query = "" if ok else "?ok=0&error=" + urllib.parse.quote(str(error or "Isaac 端失敗"))
                        self._request(f"/api/events/{seq}/done{query}", data=b"")
                    except (urllib.error.URLError, OSError, ValueError):
                        with self.lock:
                            self.queue.done_seqs.append((seq, ok, error))   # retry next round
            except (urllib.error.URLError, OSError, ValueError) as exc:
                with self.lock:
                    self.error = str(getattr(exc, "reason", exc))
            time.sleep(self.poll_sec)

    def close(self):
        self._stop = True

    # ---- main loop API
    @property
    def online(self):
        return self.server_url is not None and time.monotonic() - self.info_t < OFFLINE_SEC

    def gift_for_cmd(self):
        with self.lock:
            return self.queue.current()

    def on_telemetry(self, telem, new_session=False):
        if telem is None:
            return
        with self.lock:
            if new_session:
                self.queue.reset_isaac()
            self.queue.acknowledge(telem.get("gift_ack"), telem.get("gift_last"))

    def restore(self, target=None):
        with self.lock:
            gift_id = self.queue.restore(target)
        self.local_status = ("復原原本的禮物…", time.monotonic() + 3.0)
        return gift_id

    def public_url(self):
        with self.lock:
            return (self.info or {}).get("public_url") if self.online else None

    def qr(self, pixels=180):
        """QR code image (BGR) of the server's public URL, cached; None when offline."""
        url = self.public_url()
        if url is None:
            return None
        if url != self._qr_url:
            self._qr_url, self._qr = url, render_qr(url, pixels)
        return self._qr

    def status(self, telem=None):
        """Short status for the dashboard: (title, detail, swapped dict)."""
        swapped = (telem or {}).get("gifts") or {}
        now = time.monotonic()
        if self.local_status and now < self.local_status[1]:
            return self.local_status[0], "", swapped
        if self.server_url is None:
            return "禮物服務未啟動", "啟動 gift_server.py 後掃碼上傳照片", swapped
        if not self.online:
            return "連不上禮物服務", self.error or "等待 gift_server.py", swapped
        info = self.info or {}
        pending = None
        with self.lock:
            if self.queue.pending:
                pending = self.queue.pending[0]
        if pending is not None:
            return ("正在放到桌上…" if pending["op"] == "apply" else "復原中…"), pending.get("label") or "", swapped
        recent = (info.get("recent") or [None])[0]
        trellis = info.get("trellis") or {}
        if recent and recent["state"] in ("queued", "generating"):
            return "正在生成 3D 模型", recent.get("message") or "", swapped
        if recent and recent["state"] == "failed" and now - recent.get("updated", 0) < 30:
            return "生成失敗", recent.get("message") or "", swapped
        if info.get("backend") == "trellis" and not trellis.get("warm"):
            detail = "TRELLIS 載入中…" if trellis.get("alive") else "TRELLIS 無法啟動，改用照片盒子"
            return "掃碼上傳照片", detail, swapped
        return "掃碼上傳照片", "用手機拍你喜歡的禮物，放到桌上", swapped


def render_qr(text, pixels=180):
    """Black-on-white QR code as a BGR image, ``pixels`` wide, with a quiet zone."""
    import cv2
    try:
        encoder = cv2.QRCodeEncoder.create()
        modules = encoder.encode(text)
    except (AttributeError, cv2.error):
        return None
    if modules is None or modules.size == 0:
        return None
    n = modules.shape[0]
    margin = 2
    quiet = np.full((n + 2 * margin, n + 2 * margin), 255, np.uint8)
    quiet[margin:margin + n, margin:margin + n] = modules
    scale = max(1, pixels // quiet.shape[0])
    img = cv2.resize(quiet, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    pad = pixels - img.shape[0]
    if pad > 0:
        img = cv2.copyMakeBorder(img, pad // 2, pad - pad // 2, pad // 2, pad - pad // 2, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
