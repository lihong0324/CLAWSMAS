"""The phone upload server end to end with the photo-box backend (no GPU, no network)."""

import io
import json
from pathlib import Path
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "mm_gripper"))
import gift_server  # noqa: E402
import glb_mesh  # noqa: E402

PIL = pytest.importorskip("PIL.Image")


def _jpeg(width=640, height=480, rotate_exif=True):
    from PIL import Image
    image = Image.new("RGB", (width, height), (20, 120, 200))
    for x in range(0, width, 40):
        image.paste((250, 240, 30), (x, 0, x + 20, height // 2))
    out = io.BytesIO()
    exif = None
    if rotate_exif:
        exif = Image.Exif()
        exif[0x0112] = 6                                     # orientation: rotate 90 CW on display
    image.save(out, "JPEG", exif=exif.tobytes() if exif else b"")
    return out.getvalue()


@pytest.fixture
def server(tmp_path):
    service = gift_server.GiftService(tmp_path / "gifts", backend="photo", public_url="http://10.0.0.5:50580/")
    httpd = gift_server.serve(service, "127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        yield base, service
    finally:
        httpd.shutdown()
        httpd.server_close()
        service.close()


def _get(url):
    with urllib.request.urlopen(url, timeout=5) as resp:
        return resp.status, resp.read(), resp.headers.get("Content-Type", "")


def _post(url, data=b"", content_type="application/octet-stream"):
    req = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": content_type})
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read())


def _wait(base, job_id, states, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = json.loads(_get(f"{base}/api/jobs/{job_id}")[1])
        if job["state"] in states:
            return job
        time.sleep(0.05)
    raise AssertionError(f"job stayed {job['state']}")


def test_upload_generates_event_model_and_phone_status_round_trip(server):
    base, service = server
    status, page, ctype = _get(base + "/")
    assert status == 200 and "text/html" in ctype and "做一個你的禮物".encode() in page
    info = json.loads(_get(base + "/api/info")[1])
    assert info["public_url"] == "http://10.0.0.5:50580/" and info["backend"] == "photo"

    _, job = _post(f"{base}/api/upload?target=cylinder&name=%E9%8B%81%E7%AE%94%E5%8C%85", _jpeg(), "image/jpeg")
    assert job["state"] == "queued" and job["target"] == "cylinder" and job["name"] == "鋁箔包"
    job = _wait(base, job["id"], {"ready"})
    assert job["backend"] == "photo" and job["faces"] == 12 and job["model"] == f"/models/{job['id']}.glb"
    assert job["cutout"] is None or job["cutout"].endswith("cutout.png")

    events = json.loads(_get(base + "/api/events?since=0")[1])
    assert events["boot"] == service.events.boot
    (event,) = events["events"]
    assert event["op"] == "apply" and event["target"] == "cylinder" and event["label"] == "鋁箔包"
    assert event["fit"] == "stretch" and event["url"] == f"http://10.0.0.5:50580/models/{job['id']}.glb"
    assert json.loads(_get(f"{base}/api/events?since={event['seq']}")[1])["events"] == []

    status, glb, ctype = _get(f"{base}/models/{job['id']}.glb")
    assert status == 200 and ctype == "model/gltf-binary"
    mesh = glb_mesh.load_glb(glb)
    assert mesh.faces.shape == (12, 3) and mesh.texture[0] == "image/jpeg"
    # EXIF orientation 6 turns the 640x480 photo upright (480 wide, 640 tall)
    from PIL import Image
    assert Image.open(io.BytesIO(mesh.texture[1])).size == (480, 640)
    assert (service.store.path(job["id"], "photo.jpg")).is_file()

    _post(f"{base}/api/events/{event['seq']}/done")
    assert json.loads(_get(f"{base}/api/jobs/{job['id']}")[1])["state"] == "applied"
    assert json.loads(_get(base + "/api/events?since=0")[1])["events"] == []

    _, restore = _post(f"{base}/api/jobs/{job['id']}/restore")
    assert json.loads(_get(f"{base}/api/jobs/{job['id']}")[1])["state"] == "restoring"
    (event,) = json.loads(_get(base + "/api/events?since=0")[1])["events"]
    assert event["seq"] == restore["seq"] and event["op"] == "restore" and event["target"] == "cylinder"
    _post(f"{base}/api/events/{event['seq']}/done")
    assert json.loads(_get(f"{base}/api/jobs/{job['id']}")[1])["state"] == "restored"
    assert json.loads(_get(base + "/api/info")[1])["recent"][0]["state"] == "restored"


def test_bad_requests_are_rejected_clearly(server):
    base, _ = server
    with pytest.raises(urllib.error.HTTPError) as exc:
        _post(f"{base}/api/upload?target=teapot", _jpeg())
    assert exc.value.code == 400 and "target" in json.loads(exc.value.read())["error"]
    with pytest.raises(urllib.error.HTTPError) as exc:
        _post(f"{base}/api/upload?target=cube", b"this is not an image")
    assert exc.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as exc:
        _post(f"{base}/api/upload?target=cube", b"")
    assert exc.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as exc:
        _get(f"{base}/api/jobs/nope")
    assert exc.value.code == 404
    with pytest.raises(urllib.error.HTTPError) as exc:
        _get(f"{base}/models/../../etc/passwd")
    assert exc.value.code == 404
    _, restore_all = _post(f"{base}/api/restore")
    (event,) = json.loads(_get(base + "/api/events?since=0")[1])["events"]
    assert event["seq"] == restore_all["seq"] and event["target"] is None and event["job"] is None


def test_jobs_survive_restart_and_interrupted_ones_fail_honestly(tmp_path):
    service = gift_server.GiftService(tmp_path / "gifts", backend="photo", public_url="http://x/")
    job = service.upload("bar", "", _jpeg(rotate_exif=False))
    for _ in range(100):
        if service.job(job["id"])["state"] == "ready":
            break
        time.sleep(0.05)
    service.store.update(job["id"], state="generating")           # pretend we died mid-job
    service.close()
    again = gift_server.GiftService(tmp_path / "gifts", backend="photo", public_url="http://x/")
    try:
        reloaded = again.job(job["id"])
        assert reloaded["state"] == "failed" and "重新啟動" in reloaded["message"]
        assert reloaded["model"] == f"/models/{job['id']}.glb"      # the file is still served
    finally:
        again.close()


def test_photo_box_cli_writes_a_loadable_glb(tmp_path):
    photo = tmp_path / "p.jpg"
    photo.write_bytes(_jpeg(rotate_exif=False))
    out = tmp_path / "box.glb"
    assert gift_server.main(["--once", str(photo), str(out)]) == 0
    mesh = glb_mesh.load_glb(out.read_bytes())
    assert mesh.points.shape == (24, 3) and mesh.uvs is not None
