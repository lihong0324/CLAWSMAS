"""Isaac side of 掃碼換禮物: swap a gift's *look* for a generated mesh, keep its physics.

The rigid body stays exactly what mm_gripper_setup.py built (box / cylinder
collider, mass, friction, size), so grasping feels identical. We only
  1. author ``visibility = invisible`` on the original prim (a session sublayer),
  2. add a render-only UsdGeom.Mesh elsewhere in the stage, posed every physics
     step from the rigid body's pose through the fit computed by gift_fit.
Restoring removes that sublayer: the original look returns untouched.

``GiftSwapper`` holds the state machine (dedup by gift id, downloads in a
thread, acknowledgements for telemetry) and talks to a small backend; the USD
backend lives here too, but the state machine is testable with a fake one.
"""

import os
import queue
import threading
import time
import urllib.request

import numpy as np

import gift_fit
import glb_mesh

GIFT_ROOT = "/World/mm_gripper/gifts"
_LAYER_MARKER = "mm_gripper_gift"
_GIFT_LAYERS = globals().get("_GIFT_LAYERS", {})     # keep anonymous layers alive across reloads
DOWNLOAD_TIMEOUT = 60.0
MAX_FACES = 400000


class GiftSwapper:
    def __init__(self, backend, objects, cache_dir, log=print):
        self.backend = backend
        self.objects = objects
        self.index = {o["name"]: i for i, o in enumerate(objects)}
        self.cache_dir = cache_dir
        self.log = log
        self.active = {}                      # object index -> {"job", "label", "faces", "local": 4x4}
        self.ack = 0
        self.last = None                      # {"id", "ok", "error"} of the last processed gift
        self._inbox = queue.Queue()
        self._busy = {}                       # gift id -> thread (download in progress)
        os.makedirs(cache_dir, exist_ok=True)

    # ---- commands from the gesture side
    def handle(self, gift):
        """A ``gift`` dict from a cmd packet; repeated packets are ignored by id."""
        if not isinstance(gift, dict):
            return
        try:
            gid = int(gift.get("id", 0))
        except (TypeError, ValueError):
            return
        if gid <= self.ack or gid in self._busy:
            return
        op = gift.get("op")
        if op == "restore":
            target = gift.get("target")
            if target is None:
                self.restore()
            elif target in self.index:
                self.restore(self.index[target])
            self._finish(gid, True)
        elif op == "apply":
            i = self.index.get(gift.get("target"))
            if i is None or not gift.get("url"):
                self._finish(gid, False, f"不認得的目標 {gift.get('target')!r}")
                return
            info = {"gid": gid, "index": i, "url": str(gift["url"]), "label": str(gift.get("label") or "小朋友的禮物"),
                    "job": gift.get("job"), "stretch": gift.get("fit") == "stretch"}
            thread = threading.Thread(target=self._download, args=(info,), daemon=True)
            self._busy[gid] = thread
            thread.start()
        else:
            self._finish(gid, False, f"不認得的指令 {op!r}")

    def _download(self, info):
        """Fetch + parse + fit off the main thread; only USD authoring happens in step()."""
        try:
            with urllib.request.urlopen(info["url"], timeout=DOWNLOAD_TIMEOUT) as resp:
                data = resp.read()
            mesh = glb_mesh.load_glb(data)
            if len(mesh.faces) > MAX_FACES:
                raise ValueError(f"模型太大（{len(mesh.faces)} 個三角形）")
            obj = self.objects[info["index"]]
            points = gift_fit.yup_to_zup(mesh.points)
            fit = gift_fit.fit_in_object(points, obj["shape"], obj["size"], stretch=info["stretch"])
            self._inbox.put((info, mesh, fit, None))
        except Exception as exc:                                  # noqa: BLE001  reported through telemetry
            self._inbox.put((info, None, None, f"{type(exc).__name__}: {exc}"))

    # ---- per physics step
    def step(self, positions, quats):
        """Apply finished downloads, then pose every visual mesh from the rigid bodies."""
        while True:
            try:
                info, mesh, fit, error = self._inbox.get_nowait()
            except queue.Empty:
                break
            self._busy.pop(info["gid"], None)
            if error is not None:
                self.log(f"[禮物] {info['label']} 下載 / 讀取失敗：{error}")
                self._finish(info["gid"], False, error)
                continue
            try:
                i = info["index"]
                self.backend.apply(i, mesh, fit)
                self.active[i] = {"job": info["job"], "label": info["label"], "faces": int(len(mesh.faces)),
                                  "local": fit.matrix(), "fill": fit.fill}
                self.log(f"[禮物] {self.objects[i]['name']} 換成「{info['label']}」（{len(mesh.faces)} 面，"
                         f"填滿 {fit.fill * 100:.0f}%，物理不變）")
                self._finish(info["gid"], True)
            except Exception as exc:                              # noqa: BLE001
                self.log(f"[禮物] 放進場景失敗：{exc}")
                self.backend.restore(info["index"])
                self.active.pop(info["index"], None)
                self._finish(info["gid"], False, f"{type(exc).__name__}: {exc}")
        if self.active and positions is not None:
            positions = np.asarray(positions, dtype=float).reshape(-1, 3)
            quats = np.asarray(quats, dtype=float).reshape(-1, 4)
            for i, info in self.active.items():
                self.backend.sync(i, gift_fit.world_matrix(positions[i], quats[i], info["local"]))

    def restore(self, index=None):
        targets = list(self.active) if index is None else [index]
        for i in targets:
            if i in self.active:
                self.backend.restore(i)
                self.active.pop(i, None)
                self.log(f"[禮物] {self.objects[i]['name']} 換回原本的樣子")

    def _finish(self, gid, ok, error=None):
        self.ack = max(self.ack, gid)
        self.last = {"id": gid, "ok": bool(ok), "error": error}

    # ---- queries
    def visual_path(self, index):
        return self.backend.visual_path(index) if index in self.active else None

    def state(self):
        """Telemetry: acknowledgement plus what is currently swapped."""
        return {"gift_ack": self.ack, "gift_last": self.last,
                "gifts": {self.objects[i]["name"]: {"job": info["job"], "label": info["label"], "faces": info["faces"]}
                          for i, info in self.active.items()}}

    @property
    def pending(self):
        return len(self._busy) + self._inbox.qsize()


class UsdGiftBackend:
    """Session-layer USD authoring for one Isaac stage."""

    def __init__(self, stage, objects, cache_dir):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
        self.Gf, self.Sdf, self.Usd, self.UsdGeom, self.UsdShade, self.Vt = Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
        self.stage = stage
        self.objects = objects
        self.cache_dir = cache_dir
        self._ops = {}                        # index -> xformOp attribute of the visual mesh
        self._layers = {}                     # index -> our session sublayer
        for i in range(len(objects)):         # a previous run of the script may have left swaps behind
            self.restore(i)

    def visual_path(self, index):
        return f"{GIFT_ROOT}/{self.objects[index]['name']}"

    def _layer_key(self, index):
        return f"{_LAYER_MARKER}:{self.objects[index]['name']}"

    def restore(self, index):
        session = self.stage.GetSessionLayer()
        key = self._layer_key(index)
        for identifier in list(session.subLayerPaths):
            layer = self.Sdf.Layer.Find(identifier)
            if layer and layer.customLayerData.get(_LAYER_MARKER) == key:
                session.subLayerPaths.remove(identifier)
                _GIFT_LAYERS.pop(identifier, None)
        self._ops.pop(index, None)
        self._layers.pop(index, None)

    def apply(self, index, mesh, fit):
        self.restore(index)
        obj = self.objects[index]
        layer = self.Sdf.Layer.CreateAnonymous(f"mm_gripper_gift_{obj['name']}.usda")
        layer.customLayerData = {_LAYER_MARKER: self._layer_key(index)}
        _GIFT_LAYERS[layer.identifier] = layer
        self._layers[index] = layer
        self.stage.GetSessionLayer().subLayerPaths.insert(0, layer.identifier)
        try:
            with self.Usd.EditContext(self.stage, layer):
                self._author(index, obj, mesh)
        except Exception:
            self.restore(index)
            raise

    def _author(self, index, obj, mesh):
        Gf, Sdf, UsdGeom, UsdShade, Vt = self.Gf, self.Sdf, self.UsdGeom, self.UsdShade, self.Vt
        prim = self.stage.GetPrimAtPath(obj["path"])
        if not prim.IsValid():
            raise RuntimeError(f"找不到物體 {obj['path']}")
        UsdGeom.Imageable(prim).MakeInvisible()       # the collider keeps simulating; only rendering stops

        UsdGeom.Xform.Define(self.stage, GIFT_ROOT)
        path = self.visual_path(index)
        geom = UsdGeom.Mesh.Define(self.stage, path)
        points = gift_fit.yup_to_zup(mesh.points).astype(np.float32)
        geom.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
        geom.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(mesh.faces), 3, np.int32)))
        geom.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(mesh.faces.astype(np.int32).reshape(-1)))
        geom.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        geom.CreateDoubleSidedAttr(True)
        lo, hi = points.min(axis=0), points.max(axis=0)
        geom.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))]))
        normals = mesh.normals if mesh.normals is not None else glb_mesh.face_normals_to_vertices(mesh.points, mesh.faces)
        geom.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(gift_fit.yup_to_zup(normals).astype(np.float32)))
        geom.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        api = UsdGeom.PrimvarsAPI(geom)
        if mesh.colors is not None:
            color = api.CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex)
            color.Set(Vt.Vec3fArray.FromNumpy(np.clip(mesh.colors, 0, 1).astype(np.float32)))
        else:
            geom.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.85, 0.85, 0.85)]))
        if mesh.uvs is not None and mesh.texture is not None:
            st = api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            uv = mesh.uvs.astype(np.float32).copy()
            uv[:, 1] = 1.0 - uv[:, 1]                  # glTF v runs down, USD st runs up
            st.Set(Vt.Vec2fArray.FromNumpy(uv))
            self._bind_texture(geom.GetPrim(), obj["name"], mesh.texture)
        xform = UsdGeom.Xformable(geom.GetPrim())
        xform.ClearXformOpOrder()
        self._ops[index] = xform.AddTransformOp()
        self._ops[index].Set(Gf.Matrix4d(1.0))

    def _bind_texture(self, prim, name, texture):
        Sdf, UsdShade = self.Sdf, self.UsdShade
        mime, data = texture
        ext = ".jpg" if "jpeg" in mime or "jpg" in mime else ".png"
        file_path = os.path.join(self.cache_dir, f"{name}_{int(time.time() * 1000)}{ext}")
        with open(file_path, "wb") as f:
            f.write(data)
        mat_path = f"{GIFT_ROOT}/Materials/{name}"
        material = UsdShade.Material.Define(self.stage, mat_path)
        surface = UsdShade.Shader.Define(self.stage, mat_path + "/Surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
        surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        reader = UsdShade.Shader.Define(self.stage, mat_path + "/StReader")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(self.stage, mat_path + "/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(file_path)
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)

    def sync(self, index, world):
        op, layer = self._ops.get(index), self._layers.get(index)
        if op is None or layer is None:
            return
        # Gf.Matrix4d is row-vector (p' = p M); our matrices are column-vector (p' = M p).
        with self.Usd.EditContext(self.stage, layer):
            op.Set(self.Gf.Matrix4d(*np.asarray(world, dtype=float).T.reshape(-1).tolist()))
