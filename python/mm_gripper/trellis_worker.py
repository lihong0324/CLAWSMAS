"""TRELLIS image-to-3D worker for the gift server (runs in the TRELLIS venv, not mm_game).

    <trellis venv python> trellis_worker.py --base ~/Desktop/3d_point_cloud/research/model_comparison

The server starts this once and talks over pipes, one JSON object per line:
    stdin:   {"job": "...", "image": "/path/photo.jpg", "out": "/path/model.glb", "cutout": "/path/cutout.png"}
    stdout:  {"job": "...", "status": "generating" | "ready" | "failed", ...}
A plain ``{"status": "warm"}`` line is printed once the models are loaded.

Memory policy (the GPU is shared with Isaac Sim): weights live on the CPU between
jobs and move to the GPU only while a photo is being processed; during the dense
mesh decode the idle sampler/encoder weights are offloaded again (the same
"memory safe" trick the research scripts use; the math is unchanged).

Output: a Y-up GLB with per-vertex colors, decimated to at most --max-faces
triangles, plus the background-removed cutout PNG for the phone page.
"""

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
SS = {"steps": 12, "cfg_strength": 7.5}         # same sampler settings as the lab's benchmarks
SLAT = {"steps": 12, "cfg_strength": 3.0}
SEED = 42
MODEL_NAMES = ("sparse_structure_decoder", "sparse_structure_flow_model", "slat_decoder_mesh", "slat_flow_model")


def emit(**fields):
    sys.stdout.write(json.dumps(fields, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def configure_environment(base):
    cache = base / "cache"
    os.environ["HF_HUB_CACHE"] = str(cache / "huggingface")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TORCH_HOME"] = str(cache / "torch")
    os.environ.setdefault("XDG_CACHE_HOME", str(cache))
    os.environ["U2NET_HOME"] = str(cache / "rembg")
    os.environ["ATTN_BACKEND"] = "xformers"
    os.environ["SPARSE_ATTN_BACKEND"] = "xformers"
    os.environ["SPCONV_ALGO"] = "native"
    os.environ.setdefault("CUDA_HOME", str(base / "cuda-12.4"))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


class Trellis:
    def __init__(self, base, idle_device="cpu"):
        import torch
        sys.path.insert(0, str(base / "TRELLIS"))
        from trellis import models
        from trellis.pipelines import TrellisImageTo3DPipeline, samplers

        self.torch = torch
        self.idle_device = idle_device
        weights = json.loads((base / "trellis_weights.json").read_text())
        snapshot = Path(weights["snapshot"])
        cfg = json.loads((snapshot / "pipeline.json").read_text())["args"]
        loaded = {name: models.from_pretrained(str(snapshot / cfg["models"][name])) for name in MODEL_NAMES}
        self.pipe = TrellisImageTo3DPipeline(
            models=loaded,
            sparse_structure_sampler=getattr(samplers, cfg["sparse_structure_sampler"]["name"])(
                **cfg["sparse_structure_sampler"]["args"]),
            slat_sampler=getattr(samplers, cfg["slat_sampler"]["name"])(**cfg["slat_sampler"]["args"]),
            slat_normalization=cfg["slat_normalization"], image_cond_model=cfg["image_cond_model"])
        self.pipe.sparse_structure_sampler_params = cfg["sparse_structure_sampler"]["params"]
        self.pipe.slat_sampler_params = cfg["slat_sampler"]["params"]
        # Weights are loaded on the CPU (DINOv2 included); they only move to the GPU per job
        # when idle_device is "cpu", so warming up never competes with Isaac Sim for VRAM.
        self._decode = self.pipe.decode_slat
        self.pipe.decode_slat = self._decode_with_offload
        self.rembg = None
        if idle_device == "gpu":
            self.pipe.cuda()

    def park(self):
        """Move weights off the GPU between jobs so Isaac Sim keeps its VRAM."""
        if self.idle_device == "cpu":
            self.pipe.cpu()
            gc.collect()
            self.torch.cuda.empty_cache()

    def _decode_with_offload(self, slat, formats):
        unused = [n for n in self.pipe.models if n != "slat_decoder_mesh"]
        for n in unused:
            self.pipe.models[n].cpu()
        self.torch.cuda.empty_cache()
        try:
            return self._decode(slat, formats)
        finally:
            for n in unused:
                self.pipe.models[n].cuda()

    def cutout(self, image):
        """Background removal with ISNet (CPU) and largest-component cleanup, as in the lab scripts."""
        import numpy as np
        from PIL import Image
        from rembg import new_session, remove
        from scipy.ndimage import binary_dilation, label

        if self.rembg is None:
            self.rembg = new_session("isnet-general-use", providers=["CPUExecutionProvider"])
        rgba = remove(image, session=self.rembg).convert("RGBA")
        alpha = np.array(rgba.getchannel("A"))
        labels, _ = label(alpha >= 128)
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        if sizes.max() == 0:
            raise ValueError("照片裡找不到物體（背景去除後是空的），請把禮物放在單純的背景前再拍一次")
        support = binary_dilation(labels == int(sizes.argmax()), iterations=5)
        alpha[~support] = 0
        rgba.putalpha(Image.fromarray(alpha))
        return rgba

    def generate(self, image_path, out_path, cutout_path, max_faces):
        import numpy as np
        from PIL import Image, ImageOps
        torch = self.torch

        image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
        image.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
        rgba = self.cutout(image)
        if cutout_path:
            preview = rgba.copy()
            preview.thumbnail((512, 512))
            preview.save(cutout_path)
        processed = self.pipe.preprocess_image(rgba)
        self.pipe.cuda()
        try:
            t0 = time.perf_counter()
            with torch.inference_mode():
                outputs = self.pipe.run(processed, num_samples=1, seed=SEED,
                                        sparse_structure_sampler_params=SS, slat_sampler_params=SLAT,
                                        formats=["mesh"], preprocess_image=False)
            raw = outputs["mesh"][0]
            vertices = raw.vertices.detach().float().cpu().numpy()
            faces = raw.faces.detach().cpu().numpy()
            colors = None
            if raw.vertex_attrs is not None:
                colors = np.clip(raw.vertex_attrs[:, :3].detach().float().cpu().numpy(), 0, 1)
            seconds = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated() / 2 ** 30
            torch.cuda.reset_peak_memory_stats()
        finally:
            del outputs
            self.park()
        info = export_glb(vertices, faces, colors, out_path, max_faces)
        info.update(seconds=round(seconds, 2), peak_gb=round(peak, 2))
        return info


def export_glb(vertices, faces, colors, out_path, max_faces):
    """Decimate (keeping vertex colors), convert Z-up -> Y-up, write a GLB."""
    import numpy as np
    sys.path.insert(0, str(HERE))
    import glb_mesh

    raw_faces = int(len(faces))
    if len(faces) > max_faces:
        import open3d as o3d
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices.astype(np.float64)),
                                         o3d.utility.Vector3iVector(faces.astype(np.int32)))
        if colors is not None:
            mesh.vertex_colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=int(max_faces))
        mesh.remove_unreferenced_vertices()
        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.triangles)
        colors = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None
    yup = np.stack([vertices[:, 0], vertices[:, 2], -vertices[:, 1]], axis=1)      # Z-up -> Y-up
    normals = glb_mesh.face_normals_to_vertices(yup, faces)
    mesh = glb_mesh.GlbMesh(yup, faces, normals=normals, colors=colors)
    Path(out_path).write_bytes(glb_mesh.save_glb(mesh, generator="mm_gripper trellis_worker"))
    lo, hi = mesh.bounds
    return {"faces": int(len(faces)), "raw_faces": raw_faces, "vertices": int(len(vertices)),
            "extent": [round(float(v), 4) for v in (hi - lo)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="TRELLIS research folder (TRELLIS/, cache/, trellis_weights.json)")
    ap.add_argument("--max-faces", type=int, default=60000)
    ap.add_argument("--idle", choices=("cpu", "gpu"), default="cpu", help="where weights wait between jobs")
    ap.add_argument("--once", nargs=3, metavar=("IMAGE", "OUT_GLB", "CUTOUT_PNG"), help="run one job and exit")
    args = ap.parse_args()
    base = Path(args.base).expanduser().resolve()
    configure_environment(base)
    try:
        t0 = time.perf_counter()
        trellis = Trellis(base, args.idle)
        emit(status="warm", load_seconds=round(time.perf_counter() - t0, 1))
    except Exception as exc:                                   # noqa: BLE001  report, do not crash silently
        emit(status="dead", error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc())
        return 1
    if args.once:
        image, out, cutout = args.once
        emit(job="once", status="generating")
        emit(job="once", status="ready", **trellis.generate(image, out, cutout, args.max_faces))
        return 0
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            emit(status="failed", error="bad request line")
            continue
        job = req.get("job", "?")
        emit(job=job, status="generating")
        try:
            info = trellis.generate(req["image"], req["out"], req.get("cutout"), int(req.get("max_faces", args.max_faces)))
            emit(job=job, status="ready", **info)
        except Exception as exc:                               # noqa: BLE001
            oom = "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"
            emit(job=job, status="failed", error=f"{type(exc).__name__}: {exc}", oom=oom)
            try:
                trellis.park()
            except Exception:                                  # noqa: BLE001
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
