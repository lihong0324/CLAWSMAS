"""Phone upload server for "make your own gift" (掃碼換禮物).

    python gift_server.py                       # port 50580, TRELLIS if installed, else photo-box
    python gift_server.py --backend photo       # never use the GPU: a box textured with the photo
    python gift_server.py --once photo.jpg out.glb   # offline test of the photo-box fallback

Flow: the dashboard shows a QR code of ``public_url``; the child opens the page,
picks which gift to replace (方塊 / 圓柱 / 長條), takes a photo and uploads it.
The server queues a job, the TRELLIS worker (trellis_worker.py, separate venv)
turns it into a GLB, and the job becomes an *event*. gesture_controller.py polls
``/api/events`` and forwards each event to Isaac Sim over the existing UDP link;
once Isaac confirms, the controller posts ``/api/events/<seq>/done`` and the
phone page shows "放到桌上了". Restores travel the same way.

Everything here is standard library + Pillow (for photo normalisation). The
Isaac side downloads ``/models/<job>.glb`` itself, so the two processes may run
on different machines.
"""

import argparse
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import glb_mesh  # noqa: E402

DEFAULT_PORT = 50580
DEFAULT_ROOT = HERE.parent / "data" / "gifts"
DEFAULT_TRELLIS_BASE = Path.home() / "Desktop" / "3d_point_cloud" / "research" / "model_comparison"
TARGETS = {"cube": "方塊", "cylinder": "圓柱", "bar": "長條"}
MAX_UPLOAD = 25 * 1024 * 1024
JOB_TIMEOUT_SEC = 240.0
PHOTO_MAX_SIDE = 1024


def lan_ip():
    """The address a phone on the same Wi-Fi should use (no packets are sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def normalise_photo(data):
    """EXIF-upright, RGB, at most PHOTO_MAX_SIDE px, JPEG. Returns (bytes, (w, h))."""
    from PIL import Image, ImageOps
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    image.thumbnail((PHOTO_MAX_SIDE, PHOTO_MAX_SIDE), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=88)
    return out.getvalue(), image.size


def photo_box_glb(photo_jpeg):
    """Fallback gift: a cube showing the photo on every face (stretched to the collider later)."""
    return glb_mesh.save_glb(glb_mesh.textured_box(photo_jpeg, (1.0, 1.0, 1.0), mime="image/jpeg"),
                             generator="mm_gripper photo-box")


class JobStore:
    """Jobs persisted as jobs/<id>/status.json so a restart keeps finished models."""

    def __init__(self, root):
        self.root = Path(root)
        self.jobs_dir = self.root / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.jobs = {}
        for status in self.jobs_dir.glob("*/status.json"):
            try:
                job = json.loads(status.read_text(encoding="utf-8"))
                if job.get("state") in ("queued", "generating"):
                    job.update(state="failed", message="伺服器重新啟動時中斷，請再上傳一次")
                self.jobs[job["id"]] = job
            except (ValueError, KeyError):
                continue

    def path(self, job_id, name):
        return self.jobs_dir / job_id / name

    def create(self, target, name, photo, size):
        job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        folder = self.jobs_dir / job_id
        folder.mkdir(parents=True)
        (folder / "photo.jpg").write_bytes(photo)
        job = {"id": job_id, "target": target, "name": name, "state": "queued", "backend": None,
               "message": "已收到照片，排隊中", "created": time.time(), "updated": time.time(),
               "photo_size": list(size), "faces": None, "error": None, "event_seq": None}
        with self.lock:
            self.jobs[job_id] = job
        self._save(job)
        return dict(job)

    def update(self, job_id, **fields):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            job.update(fields, updated=time.time())
            snapshot = dict(job)
        self._save(snapshot)
        return snapshot

    def get(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            return None if job is None else dict(job)

    def recent(self, limit=20):
        with self.lock:
            jobs = sorted(self.jobs.values(), key=lambda j: j["created"], reverse=True)[:limit]
            return [dict(j) for j in jobs]

    def _save(self, job):
        path = self.jobs_dir / job["id"] / "status.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)


class EventLog:
    """Monotonic apply/restore events for the gesture controller to forward to Isaac."""

    def __init__(self):
        self.boot = uuid.uuid4().hex[:8]
        self.lock = threading.Lock()
        self.events = []

    def add(self, **event):
        with self.lock:
            seq = len(self.events) + 1
            event.update(seq=seq, done=False, t=time.time())
            self.events.append(event)
            return seq

    def since(self, seq, limit=20):
        with self.lock:
            return [dict(e) for e in self.events if e["seq"] > seq and not e["done"]][:limit]

    def mark_done(self, seq):
        with self.lock:
            if 1 <= seq <= len(self.events):
                self.events[seq - 1]["done"] = True
                return dict(self.events[seq - 1])
        return None


class TrellisProcess:
    """The long-lived worker subprocess; one job at a time over JSON lines."""

    def __init__(self, python, base, max_faces, idle, on_message):
        self.cmd = [str(python), str(HERE / "trellis_worker.py"), "--base", str(base),
                    "--max-faces", str(max_faces), "--idle", idle]
        self.on_message = on_message
        self.proc = None
        self.warm = False
        self.dead_error = None
        self.lock = threading.Lock()

    def start(self):
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                return
            env = {k: v for k, v in os.environ.items()
                   if k not in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_SHLVL", "PYTHONPATH", "PYTHONHOME")}
            self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE, text=True, bufsize=1, env=env)
            self.warm, self.dead_error = False, None
            threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()
            threading.Thread(target=self._drain_stderr, args=(self.proc,), daemon=True).start()
            print(f"[禮物] 啟動 TRELLIS 工作程序：{' '.join(self.cmd)}", flush=True)

    def _pump(self, proc):
        for line in proc.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get("status") == "warm":
                self.warm = True
                print(f"[禮物] TRELLIS 模型載入完成（{msg.get('load_seconds')} 秒）", flush=True)
            elif msg.get("status") == "dead":
                self.dead_error = msg.get("error", "worker died")
                print(f"[禮物] TRELLIS 啟動失敗：{self.dead_error}\n{msg.get('trace', '')}", flush=True)
            self.on_message(msg)
        self.warm = False
        if self.dead_error is None:
            self.dead_error = f"worker exited ({proc.poll()})"
        self.on_message({"status": "dead", "error": self.dead_error})

    def _drain_stderr(self, proc):
        for line in proc.stderr:
            line = line.rstrip()
            if line and "Warning" not in line and "warn" not in line:
                print(f"[TRELLIS] {line}", flush=True)

    @property
    def alive(self):
        return self.proc is not None and self.proc.poll() is None and self.dead_error is None

    def submit(self, job_id, image, out, cutout, max_faces=None):
        req = {"job": job_id, "image": str(image), "out": str(out), "cutout": str(cutout)}
        if max_faces:
            req["max_faces"] = int(max_faces)
        try:
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            return True
        except (OSError, ValueError, AttributeError):
            return False

    def stop(self):
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.stdin.close()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()


class GiftService:
    """Owns jobs, the generator thread and the event log; the HTTP handler is thin."""

    def __init__(self, root, backend="auto", trellis_python=None, trellis_base=None, max_faces=60000,
                 idle="cpu", warm=True, public_url=None, port=DEFAULT_PORT):
        self.store = JobStore(root)
        self.events = EventLog()
        self.port = port
        self.public_url = public_url or f"http://{lan_ip()}:{port}/"
        self.queue = []
        self.cv = threading.Condition()
        self.current = None
        self.trellis = None
        self.backend = backend
        base = Path(trellis_base or os.environ.get("MM_TRELLIS_BASE") or DEFAULT_TRELLIS_BASE).expanduser()
        python = Path(trellis_python or os.environ.get("MM_TRELLIS_PYTHON") or (base / ".venv" / "bin" / "python"))
        trellis_ok = python.is_file() and (base / "TRELLIS").is_dir() and (base / "trellis_weights.json").is_file()
        if backend == "trellis" and not trellis_ok:
            raise SystemExit(f"找不到 TRELLIS 環境：{python} / {base}（設定 MM_TRELLIS_PYTHON / MM_TRELLIS_BASE）")
        if backend in ("auto", "trellis") and trellis_ok:
            self.backend = "trellis"
            self.trellis = TrellisProcess(python, base, max_faces, idle, self._worker_message)
            if warm:
                self.trellis.start()
        else:
            self.backend = "photo"
        self.stop_flag = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        print(f"[禮物] 伺服器 {self.public_url}　後端 {self.backend}　資料夾 {self.store.root}", flush=True)

    # ---- API used by the handler
    def info(self):
        return {"public_url": self.public_url, "backend": self.backend, "targets": TARGETS,
                "trellis": None if self.trellis is None else
                {"alive": self.trellis.alive, "warm": self.trellis.warm, "error": self.trellis.dead_error},
                "queue": len(self.queue) + (1 if self.current else 0), "current": self.current,
                "recent": [self._public(j) for j in self.store.recent(8)], "boot": self.events.boot}

    def _public(self, job):
        pub = {k: job.get(k) for k in ("id", "target", "name", "state", "backend", "message", "faces", "error",
                                        "event_seq", "created", "updated")}
        pub["target_name"] = TARGETS.get(job["target"], job["target"])
        pub["cutout"] = f"/jobs/{job['id']}/cutout.png" if self.store.path(job["id"], "cutout.png").is_file() else None
        pub["model"] = f"/models/{job['id']}.glb" if self.store.path(job["id"], "model.glb").is_file() else None
        return pub

    def upload(self, target, name, data):
        if target not in TARGETS:
            raise ValueError("target 必須是 cube / cylinder / bar")
        photo, size = normalise_photo(data)
        job = self.store.create(target, (name or "").strip()[:40], photo, size)
        with self.cv:
            self.queue.append(job["id"])
            self.cv.notify()
        print(f"[禮物] 新照片 {job['id']} -> {TARGETS[target]}（{size[0]}x{size[1]}）", flush=True)
        return self._public(job)

    def job(self, job_id):
        job = self.store.get(job_id)
        return None if job is None else self._public(job)

    def restore(self, target, job_id=None):
        if target is not None and target not in TARGETS:
            raise ValueError("target 必須是 cube / cylinder / bar")
        seq = self.events.add(op="restore", target=target, job=job_id)
        if job_id:
            self.store.update(job_id, state="restoring", message="正在換回原本的禮物", event_seq=seq)
        return seq

    def done(self, seq, ok=True, error=None):
        event = self.events.mark_done(int(seq))
        if event is None:
            return None
        if event.get("job"):
            if not ok:
                self.store.update(event["job"], state="failed", message="Isaac Sim 放不進去", error=error or "unknown")
            elif event["op"] == "apply":
                self.store.update(event["job"], state="applied", message="放到桌上了！去夾看看")
            else:
                self.store.update(event["job"], state="restored", message="已經換回原本的禮物")
        return event

    def close(self):
        self.stop_flag = True
        with self.cv:
            self.cv.notify_all()
        if self.trellis is not None:
            self.trellis.stop()

    # ---- generation
    def _run(self):
        while not self.stop_flag:
            with self.cv:
                while not self.queue and not self.stop_flag:
                    self.cv.wait(timeout=1.0)
                if self.stop_flag:
                    return
                job_id = self.queue.pop(0)
            self.current = job_id
            try:
                self._generate(job_id)
            except Exception as exc:                                   # noqa: BLE001
                self.store.update(job_id, state="failed", message="生成失敗", error=f"{type(exc).__name__}: {exc}")
                print(f"[禮物] {job_id} 失敗：{exc}", flush=True)
            self.current = None

    def _generate(self, job_id):
        job = self.store.get(job_id)
        photo = self.store.path(job_id, "photo.jpg")
        model = self.store.path(job_id, "model.glb")
        used = "photo"
        if self.backend == "trellis":
            self.trellis.start()
            if self._trellis_job(job_id, photo, model):
                used = "trellis"
            else:
                self.store.update(job_id, message="3D 模型生成失敗，改用照片盒子")
        if used == "photo":
            self.store.update(job_id, state="generating", backend="photo", message="正在做照片盒子")
            model.write_bytes(photo_box_glb(photo.read_bytes()))
            shutil.copyfile(photo, self.store.path(job_id, "cutout.png").with_suffix(".jpg"))
            faces = 12
        else:
            faces = self.store.get(job_id).get("faces")
        seq = self.events.add(op="apply", target=job["target"], job=job_id, label=self._label(job),
                              url=f"{self.public_url.rstrip('/')}/models/{job_id}.glb",
                              fit="stretch" if used == "photo" else "uniform")
        self.store.update(job_id, state="ready", backend=used, faces=faces, event_seq=seq,
                          message="模型完成，正在放到桌上")
        print(f"[禮物] {job_id} 完成（{used}，{faces} 面），事件 #{seq}", flush=True)

    def _label(self, job):
        return job.get("name") or ("照片盒子" if job.get("backend") == "photo" else "小朋友的禮物")

    def _trellis_job(self, job_id, photo, model):
        """Submit to the worker and wait for its verdict. Returns True when model.glb was written."""
        deadline = time.monotonic() + JOB_TIMEOUT_SEC
        while not self.trellis.warm:
            if not self.trellis.alive or time.monotonic() > deadline:
                return False
            self.store.update(job_id, state="generating", backend="trellis", message="正在載入 3D 模型程式（第一次比較久）")
            time.sleep(0.5)
        self.store.update(job_id, state="generating", backend="trellis", message="正在生成 3D 模型（約 20～40 秒）")
        self._verdict = None
        cutout = self.store.path(job_id, "cutout.png")
        if not self.trellis.submit(job_id, photo, model, cutout):
            return False
        while self._verdict is None:
            if not self.trellis.alive or time.monotonic() > deadline:
                return False
            time.sleep(0.2)
        verdict = self._verdict
        if verdict.get("status") != "ready" or not model.is_file():
            self.store.update(job_id, error=verdict.get("error"))
            print(f"[禮物] TRELLIS {job_id}：{verdict.get('error')}", flush=True)
            return False
        self.store.update(job_id, faces=verdict.get("faces"), seconds=verdict.get("seconds"),
                          peak_gb=verdict.get("peak_gb"))
        return True

    def _worker_message(self, msg):
        if msg.get("job") == self.current and msg.get("status") in ("ready", "failed"):
            self._verdict = msg
        elif msg.get("status") == "dead" and self.current is not None:
            self._verdict = {"status": "failed", "error": msg.get("error")}


# ---------------------------------------------------------------- HTTP

PAGE = r"""<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
<title>做一個你的禮物</title>
<style>
:root{--paper:#f3f2f2;--ink:#201e1d;--red:#ec3013;--muted:#6b6765;--ok:#2f8f4e}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);
font-family:"Noto Sans TC","PingFang TC","Microsoft JhengHei",system-ui,sans-serif;font-size:18px}
header{display:flex;align-items:center;gap:12px;padding:16px 20px;border-bottom:2px solid var(--ink)}
header .sq{width:18px;height:18px;background:var(--red)}header h1{font-size:22px;margin:0;font-weight:700}
main{padding:20px;max-width:520px;margin:0 auto}
.step{border:2px solid var(--ink);padding:16px;margin-bottom:16px;background:#fff}
.step h2{margin:0 0 12px;font-size:16px;color:#ae1800;letter-spacing:.05em}
.targets{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.target{border:2px solid var(--ink);padding:12px 6px;text-align:center;cursor:pointer;background:#fff;font-size:17px}
.target .chip{width:34px;height:34px;margin:0 auto 8px;border:2px solid var(--ink)}
.target.on{background:var(--ink);color:var(--paper)}
input[type=text]{width:100%;font-size:18px;padding:10px;border:2px solid var(--ink);margin-top:8px}
.btn{display:block;width:100%;padding:16px;font-size:20px;border:2px solid var(--ink);background:var(--ink);
color:var(--paper);text-align:center;cursor:pointer;margin-top:12px;font-weight:700}
.btn.ghost{background:#fff;color:var(--ink)}.btn[disabled]{opacity:.35}
#preview{width:100%;max-height:50vh;object-fit:contain;display:none;border:2px solid var(--ink);margin-top:12px;background:#ddd}
#status{display:none}.big{font-size:24px;font-weight:700}.muted{color:var(--muted);font-size:16px}
.bar{height:10px;border:2px solid var(--ink);margin:12px 0;overflow:hidden}.bar i{display:block;height:100%;
background:var(--red);width:0;transition:width .6s}
.ok{color:var(--ok)}.bad{color:#ae1800}#cutout{width:160px;height:160px;object-fit:contain;display:none;
margin-top:10px;border:2px solid var(--ink);background:#fff}
</style></head><body>
<header><div class="sq"></div><h1>做一個你的禮物</h1></header>
<main>
<div class="step" id="s1"><h2>1 · 要換掉桌上的哪一個禮物？</h2>
<div class="targets">
<div class="target" data-t="cube"><div class="chip" style="background:#a30e12"></div>紅色方塊</div>
<div class="target" data-t="cylinder"><div class="chip" style="background:#e6941f"></div>金色圓柱</div>
<div class="target" data-t="bar"><div class="chip" style="background:#0b5229"></div>綠色長條</div>
</div>
<input type="text" id="name" maxlength="40" placeholder="這是什麼？例如：鋁箔包、小恐龍（選填）"></div>
<div class="step" id="s2"><h2>2 · 拍一張你喜歡的禮物</h2>
<p class="muted" style="margin:0 0 6px">把東西放在單純的背景前面（桌面、牆壁），整個都要拍進去。</p>
<input type="file" id="file" accept="image/*" capture="environment" hidden>
<label class="btn" for="file">📷 拍照 / 選照片</label>
<img id="preview" alt="">
<button class="btn" id="upload" disabled>上傳，變成 3D 禮物！</button></div>
<div class="step" id="status"><h2>3 · 進度</h2>
<div class="big" id="title">上傳中…</div><div class="bar"><i id="fill"></i></div>
<div class="muted" id="detail"></div><img id="cutout" alt="">
<button class="btn ghost" id="restore" style="display:none">把原本的禮物換回來</button>
<button class="btn" id="again" style="display:none">再做一個</button></div>
</main>
<script>
let target=null,file=null,job=null,timer=null;
const $=s=>document.querySelector(s);
document.querySelectorAll('.target').forEach(el=>el.onclick=()=>{
 document.querySelectorAll('.target').forEach(e=>e.classList.remove('on'));el.classList.add('on');
 target=el.dataset.t;$('#upload').disabled=!(target&&file);});
$('#file').onchange=e=>{file=e.target.files[0]||null;if(file){$('#preview').src=URL.createObjectURL(file);
 $('#preview').style.display='block'}$('#upload').disabled=!(target&&file);};
$('#upload').onclick=async()=>{
 $('#upload').disabled=true;$('#status').style.display='block';$('#title').textContent='上傳中…';
 $('#detail').textContent='';$('#fill').style.width='10%';$('#cutout').style.display='none';
 $('#restore').style.display='none';$('#again').style.display='none';
 $('#status').scrollIntoView({behavior:'smooth'});
 try{
  const r=await fetch('/api/upload?target='+encodeURIComponent(target)+'&name='+encodeURIComponent($('#name').value),
   {method:'POST',headers:{'Content-Type':file.type||'application/octet-stream'},body:file});
  if(!r.ok)throw new Error((await r.json()).error||r.status);
  job=(await r.json()).id;poll();
 }catch(err){$('#title').textContent='上傳失敗';$('#title').className='big bad';
  $('#detail').textContent=String(err.message||err);$('#upload').disabled=false;}
};
const STAGE={queued:['排隊中…',20],generating:['正在生成 3D 模型…',55],ready:['模型完成，正在放到桌上…',85],
 applied:['放到桌上了！去夾看看 🎁',100],restoring:['正在換回原本的禮物…',90],restored:['已經換回原本的禮物',100],
 failed:['失敗了',100]};
async function poll(){
 try{const r=await fetch('/api/jobs/'+job);if(!r.ok)throw new Error(r.status);const j=await r.json();
  const [t,p]=STAGE[j.state]||[j.state,50];$('#title').textContent=t;$('#fill').style.width=p+'%';
  $('#title').className='big '+(j.state==='failed'?'bad':(j.state==='applied'?'ok':''));
  let d=j.message||'';if(j.backend==='photo'&&j.state!=='failed')d+='（這次用照片盒子）';
  if(j.error&&j.state==='failed')d+='：'+j.error;$('#detail').textContent=d;
  if(j.cutout){$('#cutout').src=j.cutout+'?v='+j.updated;$('#cutout').style.display='block'}
  const done=['applied','restored','failed'].includes(j.state);
  $('#restore').style.display=j.state==='applied'?'block':'none';$('#again').style.display=done?'block':'none';
  if(!done)timer=setTimeout(poll,1500);
 }catch(e){$('#detail').textContent='連不上伺服器，重試中…';timer=setTimeout(poll,3000);}
}
$('#restore').onclick=async()=>{$('#restore').disabled=true;await fetch('/api/jobs/'+job+'/restore',{method:'POST'});
 $('#restore').disabled=false;poll();};
$('#again').onclick=()=>{file=null;$('#file').value='';$('#preview').style.display='none';$('#status').style.display='none';
 $('#upload').disabled=true;window.scrollTo({top:0,behavior:'smooth'});};
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "mm_gift/1"
    service = None                                   # set by serve()

    def log_message(self, fmt, *args):               # quiet; the service prints what matters
        if os.environ.get("MM_GIFT_HTTP_LOG"):
            super().log_message(fmt, *args)

    def _send(self, status, body, content_type="application/json; charset=utf-8", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _error(self, status, message):
        self._send(status, {"error": message})

    def _file(self, path, content_type):
        if not path.is_file():
            return self._error(HTTPStatus.NOT_FOUND, "not found")
        data = path.read_bytes()
        self._send(HTTPStatus.OK, data, content_type)

    def do_GET(self):                                # noqa: N802
        url = urlsplit(self.path)
        parts = [p for p in url.path.split("/") if p]
        svc = self.service
        if not parts:
            return self._send(HTTPStatus.OK, PAGE, "text/html; charset=utf-8")
        if parts == ["api", "info"]:
            return self._send(HTTPStatus.OK, svc.info())
        if parts == ["api", "events"]:
            since = int((parse_qs(url.query).get("since") or ["0"])[0])
            return self._send(HTTPStatus.OK, {"boot": svc.events.boot, "events": svc.events.since(since)})
        if len(parts) == 3 and parts[:2] == ["api", "jobs"]:
            job = svc.job(parts[2])
            return self._send(HTTPStatus.OK, job) if job else self._error(HTTPStatus.NOT_FOUND, "no such job")
        if len(parts) == 2 and parts[0] == "models" and parts[1].endswith(".glb"):
            return self._file(svc.store.path(parts[1][:-4], "model.glb"), "model/gltf-binary")
        if len(parts) == 3 and parts[0] == "jobs" and parts[2] in ("cutout.png", "photo.jpg"):
            path = svc.store.path(parts[1], parts[2])
            if parts[2] == "cutout.png" and not path.is_file():
                path = path.with_suffix(".jpg")              # photo-box jobs keep the plain photo
            return self._file(path, "image/png" if path.suffix == ".png" else "image/jpeg")
        return self._error(HTTPStatus.NOT_FOUND, "not found")

    def do_HEAD(self):                               # noqa: N802
        self.do_GET()

    def do_POST(self):                               # noqa: N802
        url = urlsplit(self.path)
        parts = [p for p in url.path.split("/") if p]
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        svc = self.service
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_UPLOAD:
            return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "照片太大（超過 25 MB）")
        body = self.rfile.read(length) if length else b""
        try:
            if parts == ["api", "upload"]:
                if not body:
                    return self._error(HTTPStatus.BAD_REQUEST, "沒有收到照片")
                return self._send(HTTPStatus.OK, svc.upload(query.get("target", ""), query.get("name", ""), body))
            if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "restore":
                job = svc.job(parts[2])
                if job is None:
                    return self._error(HTTPStatus.NOT_FOUND, "no such job")
                return self._send(HTTPStatus.OK, {"seq": svc.restore(job["target"], job["id"])})
            if parts == ["api", "restore"]:
                return self._send(HTTPStatus.OK, {"seq": svc.restore(query.get("target") or None)})
            if len(parts) == 4 and parts[:2] == ["api", "events"] and parts[3] == "done":
                event = svc.done(parts[2], query.get("ok", "1") not in ("0", "false"), query.get("error"))
                return self._send(HTTPStatus.OK, event) if event else self._error(HTTPStatus.NOT_FOUND, "no such event")
        except ValueError as exc:
            return self._error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:                                       # noqa: BLE001  e.g. an unreadable image
            return self._error(HTTPStatus.BAD_REQUEST, f"照片無法讀取：{type(exc).__name__}: {exc}")
        return self._error(HTTPStatus.NOT_FOUND, "not found")


def serve(service, host="0.0.0.0", port=DEFAULT_PORT):
    handler = type("GiftHandler", (Handler,), {"service": service})
    httpd = ThreadingHTTPServer((host, port), handler)
    httpd.daemon_threads = True
    return httpd


def main(argv=None):
    ap = argparse.ArgumentParser(description="掃碼換禮物：手機上傳照片 -> 3D 模型 -> Isaac Sim")
    ap.add_argument("--port", type=int, default=int(os.environ.get("MM_GIFT_PORT", DEFAULT_PORT)))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--root", default=os.environ.get("MM_GIFT_ROOT", str(DEFAULT_ROOT)), help="照片 / 模型資料夾")
    ap.add_argument("--backend", choices=("auto", "trellis", "photo"), default=os.environ.get("MM_GIFT_BACKEND", "auto"))
    ap.add_argument("--trellis-python", default=None)
    ap.add_argument("--trellis-base", default=None)
    ap.add_argument("--max-faces", type=int, default=60000, help="生成模型最多保留幾個三角形（Isaac 顯示用）")
    ap.add_argument("--idle", choices=("cpu", "gpu"), default=os.environ.get("MM_TRELLIS_IDLE", "cpu"),
                    help="沒有工作時模型權重放哪裡（cpu = 把顯示記憶體留給 Isaac Sim）")
    ap.add_argument("--no-warm", action="store_true", help="不要一啟動就載入 TRELLIS（第一張照片會多等 20~30 秒）")
    ap.add_argument("--public-host", default=os.environ.get("MM_GIFT_PUBLIC_HOST"),
                    help="QR code 要用的主機位址（預設自動抓區網 IP）")
    ap.add_argument("--once", nargs=2, metavar=("PHOTO", "OUT_GLB"), help="離線測試照片盒子：讀照片、寫 GLB、結束")
    args = ap.parse_args(argv)
    if args.once:
        photo, _ = normalise_photo(Path(args.once[0]).read_bytes())
        Path(args.once[1]).write_bytes(photo_box_glb(photo))
        print(f"寫入 {args.once[1]}")
        return 0
    public = f"http://{args.public_host}:{args.port}/" if args.public_host else None
    service = GiftService(args.root, args.backend, args.trellis_python, args.trellis_base, args.max_faces,
                          args.idle, not args.no_warm, public, args.port)
    httpd = serve(service, args.host, args.port)
    print(f"[禮物] 手機請掃 QR code 或打開 {service.public_url}（Ctrl+C 結束）", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        service.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
