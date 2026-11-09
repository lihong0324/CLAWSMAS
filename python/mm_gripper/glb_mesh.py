"""Minimal glTF binary (.glb) reader / writer with only numpy.

Why not a library: the Isaac Sim side (python.sh) must not need extra packages,
and the gift models we handle are simple: triangles, positions, optional
normals, optional UV + one base-color texture, optional per-vertex colors.
That covers TRELLIS mesh exports (positions + COLOR_0) and our photo-box
fallback (positions + TEXCOORD_0 + embedded PNG texture).

Coordinates: glTF is Y-up. ``load_glb`` returns Y-up data unchanged; callers
convert (see gift_fit.yup_to_zup).
"""

import base64
import json
import struct

import numpy as np

_MAGIC = 0x46546C67
_JSON_CHUNK = 0x4E4F534A
_BIN_CHUNK = 0x004E4942
_COMPONENT_DTYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
                     5125: np.uint32, 5126: np.float32}
_TYPE_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class GlbMesh:
    """One flattened triangle mesh: all primitives merged into world (scene) space."""

    def __init__(self, points, faces, normals=None, uvs=None, colors=None, texture=None):
        self.points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        self.faces = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
        self.normals = None if normals is None else np.asarray(normals, dtype=np.float32).reshape(-1, 3)
        self.uvs = None if uvs is None else np.asarray(uvs, dtype=np.float32).reshape(-1, 2)
        self.colors = None if colors is None else np.asarray(colors, dtype=np.float32).reshape(-1, 3)
        self.texture = texture          # (mime_type, bytes) or None

    @property
    def bounds(self):
        if len(self.points) == 0:
            return np.zeros(3, np.float32), np.zeros(3, np.float32)
        return self.points.min(axis=0), self.points.max(axis=0)

    def validate(self):
        n = len(self.points)
        if n == 0 or len(self.faces) == 0:
            raise ValueError("Mesh has no geometry")
        if not np.isfinite(self.points).all():
            raise ValueError("Mesh has non-finite vertex positions")
        if self.faces.min() < 0 or self.faces.max() >= n:
            raise ValueError("Face index out of range")
        for name in ("normals", "uvs", "colors"):
            attr = getattr(self, name)
            if attr is not None and len(attr) != n:
                raise ValueError(f"{name} count {len(attr)} != vertex count {n}")
        return self


# ---------------------------------------------------------------- reading


def _parse_container(data):
    if len(data) < 12:
        raise ValueError("Not a GLB file (too short)")
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != _MAGIC:
        raise ValueError("Not a GLB file (bad magic)")
    if version != 2:
        raise ValueError(f"Unsupported GLB version {version}")
    offset, doc, binary = 12, None, b""
    while offset + 8 <= min(length, len(data)):
        chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
        chunk = data[offset + 8:offset + 8 + chunk_length]
        if chunk_type == _JSON_CHUNK:
            doc = json.loads(chunk.decode("utf-8"))
        elif chunk_type == _BIN_CHUNK and not binary:
            binary = chunk
        offset += 8 + chunk_length
    if doc is None:
        raise ValueError("GLB has no JSON chunk")
    return doc, binary


def _buffer_bytes(doc, binary, index):
    buffer = doc["buffers"][index]
    uri = buffer.get("uri")
    if uri is None:
        return binary
    if uri.startswith("data:"):
        return base64.b64decode(uri.split(",", 1)[1])
    raise ValueError("External buffer URIs are not supported")


def _view_bytes(doc, binary, view_index):
    view = doc["bufferViews"][view_index]
    data = _buffer_bytes(doc, binary, view["buffer"])
    start = view.get("byteOffset", 0)
    return data[start:start + view["byteLength"]], view.get("byteStride")


def _accessor(doc, binary, index):
    acc = doc["accessors"][index]
    if "sparse" in acc:
        raise ValueError("Sparse accessors are not supported")
    dtype = np.dtype(_COMPONENT_DTYPES[acc["componentType"]])
    width = _TYPE_WIDTH[acc["type"]]
    count = acc["count"]
    if "bufferView" not in acc:
        return np.zeros((count, width), dtype=dtype)
    data, stride = _view_bytes(doc, binary, acc["bufferView"])
    offset = acc.get("byteOffset", 0)
    item = dtype.itemsize * width
    if stride and stride != item:
        rows = np.frombuffer(data, dtype=np.uint8, count=stride * (count - 1) + item, offset=offset)
        rows = np.lib.stride_tricks.as_strided(rows, shape=(count, item), strides=(stride, 1))
        values = np.ascontiguousarray(rows).view(dtype).reshape(count, width)
    else:
        values = np.frombuffer(data, dtype=dtype, count=count * width, offset=offset).reshape(count, width)
    values = values.astype(np.float32) if dtype.kind == "f" else values
    if acc.get("normalized") and dtype.kind in "iu":
        values = values.astype(np.float32) / np.iinfo(dtype).max
    return values


def _node_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4)
    if "scale" in node:
        m = m @ np.diag(list(node["scale"]) + [1.0])
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        rm = np.eye(4)
        rm[:3, :3] = r
        m = rm @ m
    if "translation" in node:
        t = np.eye(4)
        t[:3, 3] = node["translation"]
        m = t @ m
    return m


def _mesh_nodes(doc):
    """Yield (mesh_index, world_matrix) for every mesh instance in the default scene."""
    nodes = doc.get("nodes", [])
    scenes = doc.get("scenes")
    if scenes:
        roots = scenes[doc.get("scene", 0)].get("nodes", [])
    else:
        children = {c for n in nodes for c in n.get("children", [])}
        roots = [i for i in range(len(nodes)) if i not in children]
    stack = [(i, np.eye(4)) for i in reversed(roots)]        # depth-first, in document order
    while stack:
        index, parent = stack.pop()
        node = nodes[index]
        world = parent @ _node_matrix(node)
        if "mesh" in node:
            yield node["mesh"], world
        stack.extend((c, world) for c in reversed(node.get("children", [])))
    if not nodes and doc.get("meshes"):
        for i in range(len(doc["meshes"])):
            yield i, np.eye(4)


def _texture_bytes(doc, binary, material):
    if material is None:
        return None
    pbr = material.get("pbrMetallicRoughness", {})
    tex = pbr.get("baseColorTexture")
    if tex is None:
        return None
    source = doc["textures"][tex["index"]].get("source")
    if source is None:
        return None
    image = doc["images"][source]
    if "bufferView" in image:
        data, _ = _view_bytes(doc, binary, image["bufferView"])
        return image.get("mimeType", "image/png"), bytes(data)
    uri = image.get("uri", "")
    if uri.startswith("data:"):
        head, payload = uri.split(",", 1)
        return head[5:].split(";")[0], base64.b64decode(payload)
    return None


def load_glb(data):
    """Parse GLB bytes into one GlbMesh (all primitives merged, scene transforms applied)."""
    doc, binary = _parse_container(data)
    parts = []
    for mesh_index, world in _mesh_nodes(doc):
        for prim in doc["meshes"][mesh_index].get("primitives", []):
            if prim.get("mode", 4) != 4:
                continue                                    # only triangle lists
            attrs = prim["attributes"]
            pos = _accessor(doc, binary, attrs["POSITION"])
            pos = (world[:3, :3] @ pos.T).T + world[:3, 3]
            if "indices" in prim:
                faces = _accessor(doc, binary, prim["indices"]).astype(np.int64).reshape(-1, 3)
            else:
                faces = np.arange(len(pos), dtype=np.int64).reshape(-1, 3)
            normals = uvs = colors = None
            if "NORMAL" in attrs:
                normals = (np.linalg.inv(world[:3, :3]).T @ _accessor(doc, binary, attrs["NORMAL"]).T).T
            if "TEXCOORD_0" in attrs:
                uvs = _accessor(doc, binary, attrs["TEXCOORD_0"])
            if "COLOR_0" in attrs:
                colors = _accessor(doc, binary, attrs["COLOR_0"])[:, :3]
            material = doc["materials"][prim["material"]] if "material" in prim else None
            texture = _texture_bytes(doc, binary, material)
            base = None
            if material is not None and texture is None and colors is None:
                factor = material.get("pbrMetallicRoughness", {}).get("baseColorFactor")
                if factor is not None:
                    base = np.array(factor[:3], dtype=np.float32)
            if base is not None:
                colors = np.broadcast_to(base, (len(pos), 3)).copy()
            parts.append((pos, faces, normals, uvs, colors, texture))
    if not parts:
        raise ValueError("GLB contains no triangle primitives")
    return _merge(parts).validate()


def _merge(parts):
    if len(parts) == 1:
        pos, faces, normals, uvs, colors, texture = parts[0]
        return GlbMesh(pos, faces, normals, uvs, colors, texture)
    # Several primitives: keep one texture only if every part shares it; UVs
    # pointing into different textures would otherwise sample the wrong image.
    textures = [p[5] for p in parts]
    texture = textures[0] if all(t is not None and t == textures[0] for t in textures) else None
    offset, pts, fcs, nrm, uv, col = 0, [], [], [], [], []
    has_normals = all(p[2] is not None for p in parts)
    has_uvs = texture is not None and all(p[3] is not None for p in parts)
    has_colors = any(p[4] is not None for p in parts)
    for pos, faces, normals, uvs, colors, _ in parts:
        pts.append(pos)
        fcs.append(faces + offset)
        if has_normals:
            nrm.append(normals)
        if has_uvs:
            uv.append(uvs)
        if has_colors:
            col.append(colors if colors is not None else np.full((len(pos), 3), 0.7, np.float32))
        offset += len(pos)
    return GlbMesh(np.concatenate(pts), np.concatenate(fcs),
                   np.concatenate(nrm) if has_normals else None,
                   np.concatenate(uv) if has_uvs else None,
                   np.concatenate(col) if has_colors else None, texture)


# ---------------------------------------------------------------- writing


def _pad(data, size=4, fill=b"\x00"):
    return data + fill * (-len(data) % size)


def save_glb(mesh, generator="mm_gripper"):
    """Serialize a GlbMesh (Y-up expected) into GLB bytes with one embedded buffer."""
    mesh.validate()
    blobs, views, accessors = [], [], []

    def add_view(raw, target=None):
        offset = sum(len(b) for b in blobs)
        blobs.append(_pad(raw))
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            view["target"] = target
        views.append(view)
        return len(views) - 1

    def add_accessor(array, component, type_name, target, normalized=False, minmax=False):
        array = np.ascontiguousarray(array)
        acc = {"bufferView": add_view(array.tobytes(), target), "componentType": component,
               "count": int(len(array)), "type": type_name}
        if normalized:
            acc["normalized"] = True
        if minmax:
            acc["min"] = [float(v) for v in array.min(axis=0)]
            acc["max"] = [float(v) for v in array.max(axis=0)]
        accessors.append(acc)
        return len(accessors) - 1

    attributes = {"POSITION": add_accessor(mesh.points.astype(np.float32), 5126, "VEC3", 34962, minmax=True)}
    if mesh.normals is not None:
        attributes["NORMAL"] = add_accessor(mesh.normals.astype(np.float32), 5126, "VEC3", 34962)
    if mesh.uvs is not None:
        attributes["TEXCOORD_0"] = add_accessor(mesh.uvs.astype(np.float32), 5126, "VEC2", 34962)
    if mesh.colors is not None:
        rgba = np.concatenate([np.clip(mesh.colors, 0, 1), np.ones((len(mesh.colors), 1), np.float32)], axis=1)
        attributes["COLOR_0"] = add_accessor((rgba * 65535 + .5).astype(np.uint16), 5123, "VEC4", 34962,
                                             normalized=True)
    indices = add_accessor(mesh.faces.astype(np.uint32).reshape(-1), 5125, "SCALAR", 34963)
    doc = {
        "asset": {"version": "2.0", "generator": generator},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": attributes, "indices": indices, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0,
                                                "roughnessFactor": 0.85}, "doubleSided": True}],
    }
    if mesh.texture is not None and mesh.uvs is not None:
        mime, raw = mesh.texture
        doc["images"] = [{"bufferView": add_view(raw), "mimeType": mime}]
        doc["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
        doc["textures"] = [{"sampler": 0, "source": 0}]
        doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
    binary = b"".join(blobs)
    doc["buffers"] = [{"byteLength": len(binary)}]
    doc["bufferViews"] = views
    doc["accessors"] = accessors
    json_chunk = _pad(json.dumps(doc, separators=(",", ":")).encode("utf-8"), fill=b" ")
    bin_chunk = _pad(binary)
    total = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)
    return b"".join([struct.pack("<III", _MAGIC, 2, total),
                     struct.pack("<II", len(json_chunk), _JSON_CHUNK), json_chunk,
                     struct.pack("<II", len(bin_chunk), _BIN_CHUNK), bin_chunk])


# ---------------------------------------------------------------- helpers


def face_normals_to_vertices(points, faces):
    """Area-weighted vertex normals; used when a source mesh has none."""
    p = points[faces]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    out = np.zeros_like(points, dtype=np.float64)
    for k in range(3):
        np.add.at(out, faces[:, k], n)
    length = np.linalg.norm(out, axis=1, keepdims=True)
    return (out / np.maximum(length, 1e-12)).astype(np.float32)


def textured_box(texture, size=(1.0, 1.0, 1.0), mime="image/png"):
    """A Y-up box whose six faces all show ``texture`` (the photo-box fallback gift).

    Each face is its own quad (24 vertices) so UVs do not have to be shared.
    """
    sx, sy, sz = (float(v) / 2 for v in size)
    # (normal, up, right) per face in Y-up; texture upright on every side.
    faces_spec = [((0, 0, 1), (0, 1, 0), (1, 0, 0)), ((0, 0, -1), (0, 1, 0), (-1, 0, 0)),
                  ((1, 0, 0), (0, 1, 0), (0, 0, -1)), ((-1, 0, 0), (0, 1, 0), (0, 0, 1)),
                  ((0, 1, 0), (0, 0, -1), (1, 0, 0)), ((0, -1, 0), (0, 0, 1), (1, 0, 0))]
    half = np.array([sx, sy, sz])
    points, normals, uvs, tris = [], [], [], []
    for n, up, right in faces_spec:
        n, up, right = (np.array(v, dtype=np.float64) for v in (n, up, right))
        base = len(points)
        for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
            corner = n + right * (2 * u - 1) + up * (2 * v - 1)
            points.append(corner * half)
            normals.append(n)
            uvs.append((u, 1 - v))                      # glTF UV origin is top-left
        tris.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
    return GlbMesh(points, tris, normals, uvs, None, (mime, texture))
