"""GLB round trips and collider fitting for generated gift models (numpy only)."""

from pathlib import Path
import io
import json
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "mm_gripper"))
import gift_fit  # noqa: E402
import glb_mesh  # noqa: E402


def _png_bytes(width=4, height=4, rgb=(200, 30, 30)):
    import zlib
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


class TestGlb:
    def test_textured_box_round_trip_keeps_geometry_uvs_and_texture(self):
        mesh = glb_mesh.textured_box(_png_bytes(), size=(0.2, 0.1, 0.3))
        data = glb_mesh.save_glb(mesh)
        assert data[:4] == b"glTF" and len(data) % 4 == 0
        back = glb_mesh.load_glb(data)
        assert back.points.shape == (24, 3) and back.faces.shape == (12, 3)
        lo, hi = back.bounds
        np.testing.assert_allclose(hi - lo, (0.2, 0.1, 0.3), atol=1e-6)
        assert back.uvs.shape == (24, 2) and back.normals.shape == (24, 3)
        assert back.texture == ("image/png", _png_bytes())
        assert back.colors is None
        # every face is a proper outward quad: normals agree with geometry
        geo = glb_mesh.face_normals_to_vertices(back.points, back.faces)
        assert (np.sum(geo * back.normals, axis=1) > 0.99).all()

    def test_vertex_colors_survive_normalized_uint16_encoding(self):
        colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.25, 0.75]])
        mesh = glb_mesh.GlbMesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 1, 2], [0, 2, 3]], colors=colors)
        back = glb_mesh.load_glb(glb_mesh.save_glb(mesh))
        np.testing.assert_allclose(back.colors, colors, atol=1e-4)
        assert back.texture is None and back.uvs is None

    def test_node_transforms_and_multiple_primitives_are_flattened(self):
        # Hand-build a GLB: two nodes instancing one triangle, one translated and scaled.
        tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
        idx = np.array([0, 1, 2], np.uint16)
        binary = tri.tobytes() + idx.tobytes() + b"\x00\x00"
        doc = {
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1]}],
            "nodes": [{"mesh": 0}, {"mesh": 0, "translation": [10, 0, 0], "scale": [2, 2, 2]}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1,
                                        "material": 0}]}],
            "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.4, 0.6, 1.0]}}],
            "buffers": [{"byteLength": len(binary)}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36},
                            {"buffer": 0, "byteOffset": 36, "byteLength": 6}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                          {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}],
        }
        js = json.dumps(doc).encode()
        js += b" " * (-len(js) % 4)
        total = 12 + 8 + len(js) + 8 + len(binary)
        data = (struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
                + struct.pack("<II", len(binary), 0x004E4942) + binary)
        mesh = glb_mesh.load_glb(data)
        assert mesh.points.shape == (6, 3) and mesh.faces.shape == (2, 3)
        np.testing.assert_allclose(mesh.points[3:], [[10, 0, 0], [12, 0, 0], [10, 2, 0]])
        assert mesh.faces[1].tolist() == [3, 4, 5]
        np.testing.assert_allclose(mesh.colors, np.tile([0.2, 0.4, 0.6], (6, 1)), atol=1e-6)

    def test_rejects_garbage_and_invalid_meshes(self):
        with pytest.raises(ValueError):
            glb_mesh.load_glb(b"not a glb file at all")
        with pytest.raises(ValueError):
            glb_mesh.GlbMesh([[0, 0, 0]], [[0, 1, 2]]).validate()
        with pytest.raises(ValueError):
            glb_mesh.GlbMesh([[0, 0, float("nan")], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]).validate()


class TestFit:
    def _cloud(self, extents, offset=(0, 0, 0)):
        rng = np.random.default_rng(0)
        pts = (rng.random((500, 3)) - 0.5) * np.asarray(extents) + np.asarray(offset)
        corners = np.array(list(np.ndindex(2, 2, 2))) - 0.5
        return np.vstack([pts, corners * np.asarray(extents) + np.asarray(offset)])

    def test_yup_to_zup_moves_height_to_z(self):
        np.testing.assert_allclose(gift_fit.yup_to_zup([[1, 2, 3]]), [[1, -3, 2]])

    def test_all_24_rotations_are_proper(self):
        rots = gift_fit.axis_rotations()
        assert len(rots) == 24
        assert all(np.isclose(np.linalg.det(r), 1) for r in rots)

    def test_uniform_fit_stays_inside_box_and_rests_on_bottom(self):
        pts = self._cloud((0.6, 0.4, 1.0), offset=(3, -2, 5))
        fit = gift_fit.fit_in_object(pts, "box", (0.081, 0.081, 0.081))
        placed = gift_fit.transform_points(fit.matrix(), pts)
        lo, hi = placed.min(axis=0), placed.max(axis=0)
        assert (lo >= -0.0405 - 1e-9).all() and (hi <= 0.0405 + 1e-9).all()
        assert lo[2] == pytest.approx(-0.0405)
        assert np.allclose(fit.scale, fit.scale[0])            # uniform
        assert fit.fill == pytest.approx(1.0)
        assert fit.rotation[2, 2] > 0.5                          # a tall object stays upright in a cube

    def test_long_object_lies_down_in_the_bar(self):
        tall = self._cloud((0.3, 0.3, 1.0))
        fit = gift_fit.fit_in_object(tall, "box", (0.054, 0.144, 0.054))
        placed = gift_fit.transform_points(fit.matrix(), tall)
        ext = placed.max(axis=0) - placed.min(axis=0)
        assert ext[1] == pytest.approx(0.144)                    # long axis along the bar
        assert ext[0] <= 0.054 + 1e-9 and ext[2] <= 0.054 + 1e-9
        assert fit.rotation[2, 2] < 0.5                          # it had to lie down

    def test_cylinder_fit_uses_true_radius_not_bounding_square(self):
        angles = np.linspace(0, 2 * np.pi, 400, endpoint=False)
        disc = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=1)
        can = np.vstack([disc * 0.5 + [0, 0, -0.5], disc * 0.5 + [0, 0, 0.5]])
        fit = gift_fit.fit_in_object(can, "cylinder", (0.081, 0.081, 0.099))
        placed = gift_fit.transform_points(fit.matrix(), can)
        radial = np.linalg.norm(placed[:, :2], axis=1).max()
        assert radial == pytest.approx(0.0405, abs=1e-6)         # fills the full diameter
        assert placed[:, 2].min() == pytest.approx(-0.0495)
        assert placed[:, 2].max() <= 0.0495 + 1e-9
        assert fit.fill == pytest.approx(1.0)
        assert fit.rotation[2, 2] > 0.5

    def test_stretch_fills_a_box_exactly_but_never_a_cylinder(self):
        cube = self._cloud((1, 1, 1))
        fit = gift_fit.fit_in_object(cube, "box", (0.054, 0.144, 0.054), stretch=True)
        ext = np.ptp(gift_fit.transform_points(fit.matrix(), cube), axis=0)
        np.testing.assert_allclose(ext, (0.054, 0.144, 0.054), atol=1e-9)
        fit = gift_fit.fit_in_object(cube, "cylinder", (0.081, 0.081, 0.099), stretch=True)
        assert np.allclose(fit.scale, fit.scale[0])

    def test_world_matrix_follows_object_pose(self):
        pts = self._cloud((1, 1, 1))
        fit = gift_fit.fit_in_object(pts, "box", (0.081, 0.081, 0.081))
        quat = (np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4))      # 90 degrees about z
        world = gift_fit.world_matrix((0.5, 0.1, 0.16), quat, fit.matrix())
        placed = gift_fit.transform_points(world, pts)
        centre = (placed.max(axis=0) + placed.min(axis=0)) / 2
        np.testing.assert_allclose(centre, (0.5, 0.1, 0.16), atol=1e-6)
        np.testing.assert_allclose(world[:3, :3] @ world[:3, :3].T / fit.scale[0] ** 2, np.eye(3), atol=1e-9)

    def test_empty_mesh_is_rejected(self):
        with pytest.raises(ValueError):
            gift_fit.fit_in_object(np.zeros((0, 3)), "box", (1, 1, 1))
