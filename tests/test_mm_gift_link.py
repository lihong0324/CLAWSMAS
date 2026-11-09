"""Gift hand-off logic on both ends, without Isaac Sim or a network: queue/ack and the swapper."""

from pathlib import Path
import sys
import threading
import time

import numpy as np
import pytest

import importlib.util

MODULE_DIR = Path(__file__).resolve().parents[1] / "python" / "mm_gripper"
sys.path.insert(0, str(MODULE_DIR))
import gift_client  # noqa: E402
import gift_swap  # noqa: E402
import glb_mesh  # noqa: E402

# mm_class has a same-named mm_protocol; other tests may already have imported it.
_spec = importlib.util.spec_from_file_location("mm_gripper_protocol_gift", MODULE_DIR / "mm_protocol.py")
proto = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(proto)

OBJECTS = [
    {"name": "cube", "shape": "box", "size": (0.081, 0.081, 0.081), "path": "/World/mm_gripper/cube"},
    {"name": "cylinder", "shape": "cylinder", "size": (0.081, 0.081, 0.099), "path": "/World/mm_gripper/cylinder"},
    {"name": "bar", "shape": "box", "size": (0.054, 0.144, 0.054), "path": "/World/mm_gripper/bar"},
]


class TestGiftQueue:
    def test_events_become_numbered_gifts_resend_until_acked_and_report_done(self):
        q = gift_client.GiftQueue()
        assert q.current() is None
        q.add_event({"seq": 7, "op": "apply", "target": "cube", "url": "http://x/models/a.glb", "label": "鋁箔包",
                     "fit": "uniform", "job": "a"})
        assert q.add_event({"seq": 7, "op": "apply", "target": "cube", "url": "http://x/models/a.glb"}) is None  # dup
        local = q.restore()
        first = q.current()
        assert first == {"id": 1, "op": "apply", "target": "cube", "url": "http://x/models/a.glb", "label": "鋁箔包",
                         "fit": "uniform", "job": "a"}
        assert q.current() == first                       # still the head: no ack yet
        assert q.acknowledge(None) == [] and q.acknowledge(0) == []
        assert q.acknowledge(1, {"id": 1, "ok": True}) == [(7, True, None)]
        assert q.current()["id"] == local and q.current()["op"] == "restore" and q.current()["target"] is None
        assert q.acknowledge(2) == []                     # local restores have no server seq to report
        assert q.current() is None and q.done_seqs == [(7, True, None)]

    def test_failed_apply_reports_error_and_restart_resends(self):
        q = gift_client.GiftQueue()
        q.add_event({"seq": 1, "op": "apply", "target": "bar", "url": "http://x/b.glb", "job": "b"})
        gift = q.current()
        assert gift["label"] == "小朋友的禮物" and gift["fit"] == "uniform"
        q.reset_isaac()
        assert q.current()["id"] == gift["id"]
        assert q.acknowledge(1, {"id": 1, "ok": False, "error": "boom"}) == [(1, False, "boom")]
        # an ack far ahead (Isaac restarted with a fresh counter) never resurrects nothing
        assert q.acknowledge(99) == []

    def test_gift_rides_inside_cmd_packets(self):
        msg = proto.make_cmd(1, 2, True, 1, [0, 0, 0], None, gift={"id": 3, "op": "restore", "target": None})
        assert proto.decode(proto.encode(msg))["gift"] == {"id": 3, "op": "restore", "target": None}
        assert "gift" not in proto.make_cmd(1, 2, True, 1, [0, 0, 0], None)


class FakeBackend:
    def __init__(self):
        self.applied, self.synced, self.restored = {}, {}, []

    def apply(self, index, mesh, fit):
        self.applied[index] = (mesh, fit)

    def sync(self, index, world):
        self.synced[index] = np.asarray(world)

    def restore(self, index):
        self.restored.append(index)
        self.applied.pop(index, None)

    def visual_path(self, index):
        return f"/World/mm_gripper/gifts/{OBJECTS[index]['name']}"


def _wait(swapper, positions, quats, predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        swapper.step(positions, quats)
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("timed out")


class TestGiftSwapper:
    @pytest.fixture
    def glb_url(self, tmp_path):
        mesh = glb_mesh.textured_box(b"\x89PNGfake", size=(1.0, 0.5, 2.0))
        path = tmp_path / "gift.glb"
        path.write_bytes(glb_mesh.save_glb(mesh))
        return path.as_uri()

    def test_apply_restore_ack_and_pose_sync(self, glb_url, tmp_path):
        backend = FakeBackend()
        logs = []
        sw = gift_swap.GiftSwapper(backend, OBJECTS, str(tmp_path / "cache"), log=logs.append)
        positions = np.array([[0.48, 0.06, 0.16], [0.6, 0.24, 0.17], [0.37, 0.25, 0.147]])
        quats = np.tile([1.0, 0, 0, 0], (3, 1))
        sw.step(positions, quats)                     # nothing to do yet
        gift = {"id": 1, "op": "apply", "target": "cylinder", "url": glb_url, "label": "鋁箔包", "fit": "uniform",
                "job": "j1"}
        sw.handle(gift)
        sw.handle(gift)                               # repeated packet while downloading: ignored
        _wait(sw, positions, quats, lambda: sw.ack == 1)
        assert sw.state()["gift_last"] == {"id": 1, "ok": True, "error": None}
        assert sw.state()["gifts"] == {"cylinder": {"job": "j1", "label": "鋁箔包", "faces": 12}}
        assert sw.visual_path(1) == "/World/mm_gripper/gifts/cylinder" and sw.visual_path(0) is None
        mesh, fit = backend.applied[1]
        # fits the cylinder collider: uniform scale, top below the lid, bottom on the table face
        placed = (fit.matrix()[:3, :3] @ np.stack([mesh.points[:, 0], -mesh.points[:, 2], mesh.points[:, 1]], 1).T).T \
            + fit.matrix()[:3, 3]
        assert placed[:, 2].min() == pytest.approx(-0.0495, abs=1e-6)
        assert placed[:, 2].max() <= 0.0495 + 1e-6
        assert np.linalg.norm(placed[:, :2], axis=1).max() <= 0.0405 + 1e-6
        world = backend.synced[1]
        np.testing.assert_allclose(world[:3, 3], positions[1] + fit.matrix()[:3, 3], atol=1e-9)
        sw.handle(gift)                               # old id: ignored
        assert sw.ack == 1 and backend.restored == []

        sw.handle({"id": 2, "op": "restore", "target": "cube"})   # not swapped: harmless, still acked
        assert sw.ack == 2 and backend.restored == [] and 1 in backend.applied
        sw.handle({"id": 3, "op": "restore", "target": None})
        assert sw.ack == 3 and backend.restored == [1] and sw.state()["gifts"] == {} and sw.visual_path(1) is None
        assert any("物理不變" in line for line in logs)

    def test_bad_target_url_or_op_fail_fast_with_an_error_for_the_phone(self, tmp_path):
        backend = FakeBackend()
        sw = gift_swap.GiftSwapper(backend, OBJECTS, str(tmp_path / "cache"), log=lambda *_: None)
        sw.handle({"id": 5, "op": "apply", "target": "teapot", "url": "file:///nope"})
        assert sw.ack == 5 and sw.last["ok"] is False and "teapot" in sw.last["error"]
        sw.handle({"id": 6, "op": "paint", "target": "cube"})
        assert sw.ack == 6 and sw.last["ok"] is False
        sw.handle({"id": 7, "op": "apply", "target": "cube", "url": (tmp_path / "missing.glb").as_uri()})
        _wait(sw, None, None, lambda: sw.ack == 7)
        assert sw.last["ok"] is False and backend.applied == {}
        sw.handle({"id": "x", "op": "apply"})         # garbage id: ignored, no crash
        sw.handle("not a dict")
        assert sw.ack == 7

    def test_backend_failure_restores_and_reports(self, glb_url, tmp_path):
        class Exploding(FakeBackend):
            def apply(self, index, mesh, fit):
                raise RuntimeError("stage gone")
        backend = Exploding()
        sw = gift_swap.GiftSwapper(backend, OBJECTS, str(tmp_path / "cache"), log=lambda *_: None)
        sw.handle({"id": 1, "op": "apply", "target": "bar", "url": glb_url, "fit": "stretch"})
        _wait(sw, None, None, lambda: sw.ack == 1)
        assert sw.last["ok"] is False and "stage gone" in sw.last["error"]
        assert backend.restored == [2] and sw.state()["gifts"] == {}


class TestGiftClientStatus:
    def test_offline_and_disabled_status_texts(self):
        client = gift_client.GiftClient(None)
        title, detail, swapped = client.status({"gifts": {"cube": {"label": "x"}}})
        assert title == "禮物服務未啟動" and swapped == {"cube": {"label": "x"}}
        assert client.qr() is None and client.gift_for_cmd() is None
        client.restore()
        assert client.gift_for_cmd()["op"] == "restore"
        assert client.status()[0] == "復原原本的禮物…"
        client.on_telemetry({"gift_ack": 1})
        assert client.gift_for_cmd() is None

    def test_qr_renders_and_decodes(self):
        cv2 = pytest.importorskip("cv2")
        img = gift_client.render_qr("http://192.168.50.177:50580/", 180)
        assert img is not None and img.shape == (180, 180, 3)
        text, *_ = cv2.QRCodeDetector().detectAndDecode(cv2.resize(img, (540, 540), interpolation=cv2.INTER_NEAREST))
        assert text == "http://192.168.50.177:50580/"

    def test_polling_thread_forwards_events_and_reports_done(self, tmp_path):
        pytest.importorskip("PIL.Image")
        import gift_server
        service = gift_server.GiftService(tmp_path / "gifts", backend="photo", public_url="http://10.0.0.5:1/")
        httpd = gift_server.serve(service, "127.0.0.1", 0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        client = gift_client.GiftClient(base, poll_sec=0.05)
        try:
            seq = service.restore("bar")
            deadline = time.monotonic() + 5
            while client.gift_for_cmd() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            gift = client.gift_for_cmd()
            assert gift["op"] == "restore" and gift["target"] == "bar" and client.online
            assert client.public_url() == "http://10.0.0.5:1/" and client.qr() is not None
            client.on_telemetry({"gift_ack": gift["id"], "gift_last": {"id": gift["id"], "ok": True}})
            deadline = time.monotonic() + 5
            while service.events.since(0) and time.monotonic() < deadline:
                time.sleep(0.02)
            assert service.events.since(0) == [] and service.events.mark_done(seq)["done"]
            assert client.status()[0] == "掃碼上傳照片"
        finally:
            client.close()
            httpd.shutdown()
            httpd.server_close()
            service.close()
