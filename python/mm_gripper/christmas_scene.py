"""Reversible, render-only Christmas dressing for the gripper workshop.

Importing the palette needs neither Isaac Sim nor USD. Call the builders while
the simulation is stopped. All authored opinions live in one disposable session
sublayer, including bindings on existing geometry and the existing key light.

Around the workshop sits a miniature snowy village (cottages, a toy train on a
ring track, lamps, a pine forest) under a painted twilight sky dome. The game
camera looks only 3 degrees above the horizon, so everything stays below about
0.9 m; anything taller than a toy sits outside the camera's orbit radius.
"""

import math
import os
import random
import struct
import tempfile
import zlib


TABLE_COLOR = (0.035, 0.115, 0.082)
BASKET_COLOR = (0.83, 0.75, 0.57)
BASKET_FLOOR_COLOR = (0.66, 0.48, 0.25)
OBJECT_COLORS = {
    "cube": (0.64, 0.035, 0.055),
    "cylinder": (0.90, 0.58, 0.12),
    "bar": (0.045, 0.32, 0.16),
}

THEME_ROOT = "/World/mm_gripper_christmas"
VILLAGE_ROOT = THEME_ROOT + "/Village"
TRAIN_PATH = VILLAGE_ROOT + "/Train"
SCORE_ROOT = THEME_ROOT + "/ScoreBoard"   # 桌子正面的計分禮物盒：一個物體一個，放進籃子就亮
SCORE_GLOW = 1.2              # 亮起來的禮物盒：自發光 = 物體顏色 × 這個倍數
TRACK_RADIUS = 2.2            # 鐵軌圈（以桌面中心為圓心），低於 0.25 m，相機拉遠也不會撞到
CAMERA_CLEAR_RADIUS = 4.6     # 相機（仰角 10°、最遠 4.5 m）繞到 4.46 m：比相機高的東西（房子、樹林）都放在這圈外面
TRAIN_SPEED_DEG = 6.5         # 小火車一圈約 55 秒
SKY_FILE = os.path.join(tempfile.gettempdir(), "mm_gripper_sky_v2.png")   # 改畫法時換版本號
FLOOR_FILE = os.path.join(tempfile.gettempdir(), "mm_gripper_floor_v2.png")
FLOOR_TILE = 4.0              # 木地板貼圖一張 = 4 m × 4 m（20 片 20 cm 寬的木板）
_LAYER_MARKER = "mm_gripper_christmas_scene"
# Sdf's layer registry is weak; keep anonymous layers alive, including reloads.
_THEME_LAYERS = globals().get("_THEME_LAYERS", {})


def clear_christmas_scene(stage):
    """Detach only our marked session sublayers; preserve every other opinion."""
    from pxr import Sdf

    session = stage.GetSessionLayer()
    for identifier in list(session.subLayerPaths):
        layer = Sdf.Layer.Find(identifier)
        if layer and layer.customLayerData.get(_LAYER_MARKER) == "v1":
            session.subLayerPaths.remove(identifier)
            _THEME_LAYERS.pop(identifier, None)


def animate_christmas_scene(stage, t):
    """Move the toy train to sim time t (seconds). Writes only into our layer."""
    from pxr import Sdf, Usd

    session = stage.GetSessionLayer()
    for identifier in session.subLayerPaths:
        layer = _THEME_LAYERS.get(identifier)
        if layer is None:
            continue
        prim = stage.GetPrimAtPath(TRAIN_PATH)
        if not prim.IsValid():
            return False
        with Usd.EditContext(stage, layer):
            prim.GetAttribute("xformOp:rotateZ").Set(float(t * TRAIN_SPEED_DEG % 360.0))
        return True
    return False


def show_score(stage, scored, total):
    """Light the fascia gift of each scored object index; dim the rest. Writes only into our layer."""
    from pxr import Usd, UsdGeom

    session = stage.GetSessionLayer()
    for identifier in session.subLayerPaths:
        layer = _THEME_LAYERS.get(identifier)
        if layer is None:
            continue
        with Usd.EditContext(stage, layer):
            for index in range(total):
                for state in ("On", "Off"):
                    prim = stage.GetPrimAtPath(f"{SCORE_ROOT}/Gift{index}/{state}")
                    if prim.IsValid():
                        visible = (index in scored) == (state == "On")
                        UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(
                            UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible)
        return True
    return False


def write_sky_texture(path=SKY_FILE, width=4096):
    """Paint a lat-long twilight sky: stars, a warm horizon glow, two ranges of
    snowy mountains and snow below the horizon (the ground plane ends at 25 m)."""
    import numpy as np

    height = width // 2
    rows = (0.5 - (np.arange(height) + 0.5) / height) * 180.0       # elevation, degrees
    cols = np.arange(width) / width * 2 * math.pi
    stops = ((90, (22, 34, 84)), (40, (52, 72, 140)), (16, (118, 120, 176)),
             (6, (214, 156, 160)), (0, (250, 198, 150)))
    sky = np.zeros((height, 3))
    for channel in range(3):
        sky[:, channel] = np.interp(rows, [e for e, _ in stops][::-1],
                                    [c[channel] for _, c in stops][::-1])
    image = np.repeat(sky[:, None, :], width, axis=1)
    elev = np.repeat(rows[:, None], width, axis=1)
    rng = np.random.default_rng(7)
    for _ in range(900):
        y = int(rng.integers(0, int(height * 0.36)))
        x = int(rng.integers(0, width))
        value = rng.uniform(150, 255)
        image[y, x] = np.maximum(image[y, x], value)
        if value > 235:
            image[y, max(0, x - 1):x + 2] = np.maximum(image[y, max(0, x - 1):x + 2], value * 0.7)
    glow = np.exp(-((cols - 1.2) % (2 * math.pi) - math.pi) ** 2 / 0.8)[None, :] * \
        np.exp(-np.clip(elev, 0, None) / 6.0)
    image += glow[:, :, None] * np.array([40.0, 18.0, -10.0])
    for peaks, scale, color, cap in ((5, 5.5, (104, 116, 160), (214, 220, 238)),
                                     (9, 3.0, (72, 82, 126), (188, 198, 224))):
        ridge = np.zeros(width)
        for k in range(1, 7):
            ridge += (1 - np.abs(np.sin(cols * peaks * k / 2 + rng.uniform(0, 6.3)))) ** 1.6 / k   # 尖峰
        ridge = (ridge - ridge.min()) / np.ptp(ridge) * scale + 0.4
        # Soft one-pixel edges: the camera magnifies this texture about 3x.
        pixel = 180.0 / height
        body = np.clip((ridge[None, :] - elev) / pixel, 0, 1)[:, :, None]
        snow = np.clip((elev - np.maximum(ridge[None, :] * 0.62, ridge[None, :] - scale * 0.3)) / (pixel * 2), 0, 1)[:, :, None]
        image = image * (1 - body) + body * (snow * np.array(cap) + (1 - snow) * np.array(color))
    image[elev < 0] = (226, 232, 242)
    return _write_png(path, np.clip(image, 0, 255).astype(np.uint8))


def write_floor_texture(path=FLOOR_FILE, size=2048):
    """Tileable old-town plank floor with snow drifts and snow packed in the seams."""
    import numpy as np

    rng = np.random.default_rng(3)
    rows = 20
    v = np.arange(size)[:, None]
    u = np.arange(size)[None, :]
    row = (v * rows) // size
    across = (v * rows % size) / size                        # 0..1 across one plank
    offsets = rng.integers(0, size, rows)[row]
    lengths = rng.choice([size // 2, size // 3, size // 4], rows)[row]   # divides size: tiles seamlessly
    along = (u - offsets) % size
    plank = row * 8 + along // lengths
    palette = np.array([(118, 70, 38), (138, 84, 46), (102, 60, 33), (150, 96, 55), (126, 78, 44), (96, 58, 34)])
    tone = rng.integers(0, len(palette), rows * 8)
    wood = palette[tone[plank]].astype(float)
    streak = np.repeat(rng.normal(0, 1, size)[:, None], size, axis=1)
    streak = (streak + np.roll(streak, 1, 0) + np.roll(streak, -1, 0)) / 3
    wave = np.sin(2 * np.pi * (across * 2.5 + 0.6 * np.sin(2 * np.pi * u * 3 / size + row)))
    wood *= (0.9 + 0.06 * streak + 0.05 * wave)[:, :, None]
    seam = (across < 0.035) | (across > 0.965) | (along % lengths < 4)
    nail = ((along % lengths - 12) ** 2 + ((across - 0.25) % 0.5 * size / rows - 0.0) ** 2 < 10) & (along % lengths < 20)
    wood[seam | nail] = (38, 24, 15)
    field = np.zeros((size, size))
    for _ in range(9):
        kx, ky = rng.integers(-4, 5, 2)
        if kx == 0 and ky == 0:
            continue
        field += np.sin(2 * np.pi * (kx * u + ky * v) / size + rng.uniform(0, 6.3)) / math.hypot(kx, ky)
    field = (field - field.mean()) / field.std() + rng.uniform(0, 0.35, (size, size))
    snow = np.clip((field - 0.75) / 0.35, 0, 1)
    snow = np.maximum(snow, seam * np.clip((field + 0.2) / 0.5, 0, 0.55))   # snow packed into the seams
    snow = np.maximum(snow, np.clip((field - 0.2) / 0.6, 0, 0.1))            # light dusting
    image = wood * (1 - snow[:, :, None]) + np.array([232, 238, 246]) * snow[:, :, None]
    return _write_png(path, np.clip(image, 0, 255).astype(np.uint8))


def _write_png(path, pixels):
    """Minimal RGB PNG writer: Isaac's Python has numpy but not necessarily an image library."""
    height, width = pixels.shape[:2]
    raw = b"".join(b"\x00" + row.tobytes() for row in pixels)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    tmp = path + f".{os.getpid()}.tmp"
    with open(tmp, "wb") as handle:
        handle.write(png)
    os.replace(tmp, path)
    return path


def apply_christmas_scene(stage, table, goal, objects):
    """Build the theme from setup's table/goal/object dictionaries, idempotently.

    The parent transforms of dynamic objects are never authored here. Their
    ribbons inherit the live simulation transform, with cube scale compensation
    isolated on a child Xform. No decoration receives a physics API.
    """
    from pxr import Sdf, Usd

    clear_christmas_scene(stage)
    layer = Sdf.Layer.CreateAnonymous("mm_gripper_christmas.usda")
    layer.customLayerData = {_LAYER_MARKER: "v1"}
    _THEME_LAYERS[layer.identifier] = layer
    stage.GetSessionLayer().subLayerPaths.insert(0, layer.identifier)
    try:
        with Usd.EditContext(stage, layer):
            _ChristmasScene(stage).build(table, goal, objects)
    except Exception:
        clear_christmas_scene(stage)
        raise
    return layer


class _ChristmasScene:
    """Small USD-only geometry helpers; all sizes below are in metres."""

    def __init__(self, stage):
        from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

        self.stage = stage
        self.Gf, self.Sdf = Gf, Sdf
        self.UsdGeom, self.UsdLux, self.UsdShade = UsdGeom, UsdLux, UsdShade
        UsdGeom.Xform.Define(stage, THEME_ROOT)
        UsdGeom.Scope.Define(stage, THEME_ROOT + "/Materials")
        self.materials = {}
        for name, color, roughness, metallic, glow in (
            ("Snow", (0.84, 0.91, 0.94), 0.88, 0.0, None),
            ("Pine", (0.018, 0.15, 0.075), 0.82, 0.0, None),
            ("PineLight", (0.035, 0.23, 0.12), 0.76, 0.0, None),
            ("Trunk", (0.20, 0.10, 0.045), 0.95, 0.0, None),
            ("Gold", (0.83, 0.52, 0.13), 0.27, 0.68, None),
            ("Red", OBJECT_COLORS["cube"], 0.38, 0.08, None),
            ("Green", OBJECT_COLORS["bar"], 0.44, 0.03, None),
            ("GiftGold", OBJECT_COLORS["cylinder"], 0.38, 0.22, None),
            ("Ivory", BASKET_COLOR, 0.64, 0.0, None),
            ("BasketFloor", BASKET_FLOOR_COLOR, 0.72, 0.0, None),
            ("Table", TABLE_COLOR, 0.58, 0.0, None),
            ("Cord", (0.065, 0.09, 0.055), 0.88, 0.0, None),
            ("WarmBulb", (1.0, 0.72, 0.30), 0.30, 0.0, (5.0, 2.8, 0.85)),
            ("Window", (1.0, 0.78, 0.42), 0.40, 0.0, (3.4, 2.1, 0.75)),
            ("LampGlow", (1.0, 0.85, 0.55), 0.30, 0.0, (9.0, 6.0, 2.4)),
            ("Wood", (0.36, 0.19, 0.09), 0.85, 0.0, None),
            ("DarkWood", (0.13, 0.065, 0.035), 0.90, 0.0, None),
            ("WallCream", (0.86, 0.76, 0.58), 0.80, 0.0, None),
            ("WallRed", (0.40, 0.055, 0.04), 0.80, 0.0, None),
            ("WallBlue", (0.30, 0.40, 0.55), 0.80, 0.0, None),
            ("WallGreen", (0.20, 0.36, 0.26), 0.80, 0.0, None),
            ("RoofRed", (0.42, 0.05, 0.05), 0.70, 0.0, None),
            ("RoofGreen", (0.05, 0.20, 0.13), 0.70, 0.0, None),
            ("RoofBrown", (0.22, 0.12, 0.07), 0.75, 0.0, None),
            ("TrackBed", (0.33, 0.27, 0.23), 0.95, 0.0, None),
            ("Rail", (0.55, 0.56, 0.60), 0.35, 0.85, None),
            ("Iron", (0.06, 0.06, 0.07), 0.55, 0.60, None),
            ("Coal", (0.025, 0.025, 0.03), 0.70, 0.0, None),
            ("Carrot", (0.92, 0.42, 0.08), 0.60, 0.0, None),
            ("Ice", (0.62, 0.80, 0.92), 0.08, 0.0, None),
            ("ScoreDark", (0.045, 0.06, 0.05), 0.70, 0.0, None),
            ("ScoreDarkRibbon", (0.10, 0.095, 0.07), 0.70, 0.0, None),
            ("ScoreLitRibbon", (1.0, 0.78, 0.30), 0.30, 0.0, (1.5, 1.0, 0.25)),
        ):
            self.materials[name] = self.material(name, color, roughness, metallic, glow)
        for name, color in OBJECT_COLORS.items():
            self.materials["ScoreLit_" + name] = self.material(
                "ScoreLit_" + name, color, 0.30, 0.0, tuple(c * SCORE_GLOW for c in color))

    def material(self, name, color, roughness, metallic, glow):
        path = THEME_ROOT + "/Materials/" + name
        material = self.UsdShade.Material.Define(self.stage, path)
        shader = self.UsdShade.Shader.Define(self.stage, path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        types = self.Sdf.ValueTypeNames
        shader.CreateInput("diffuseColor", types.Color3f).Set(self.Gf.Vec3f(*color))
        shader.CreateInput("roughness", types.Float).Set(roughness)
        shader.CreateInput("metallic", types.Float).Set(metallic)
        if glow is not None:
            shader.CreateInput("emissiveColor", types.Color3f).Set(self.Gf.Vec3f(*glow))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return material

    def bind(self, prim, material):
        # allPurpose leaves the specific material:binding:physics intact.
        api = self.UsdShade.MaterialBindingAPI.Apply(prim)
        api.Bind(self.materials[material], self.UsdShade.Tokens.weakerThanDescendants,
                 self.UsdShade.Tokens.allPurpose)

    def bind_existing(self, path, material):
        prim = self.stage.GetPrimAtPath(path)
        if prim.IsValid():
            self.bind(prim, material)

    def transform(self, prim, position, scale=None, yaw=None):
        # Only called for newly created decoration prims, never live parents.
        xform = self.UsdGeom.Xformable(prim)
        xform.AddTranslateOp().Set(self.Gf.Vec3d(*map(float, position)))
        if yaw is not None:
            xform.AddRotateZOp().Set(float(yaw))
        if scale is not None:
            xform.AddScaleOp().Set(self.Gf.Vec3f(*map(float, scale)))

    def box(self, path, position, size, material, yaw=None):
        shape = self.UsdGeom.Cube.Define(self.stage, path)
        shape.CreateSizeAttr(1.0)
        self.transform(shape.GetPrim(), position, size, yaw)
        self.bind(shape.GetPrim(), material)
        return shape

    def sphere(self, path, position, radius, material, scale=None, yaw=None):
        shape = self.UsdGeom.Sphere.Define(self.stage, path)
        shape.CreateRadiusAttr(float(radius))
        self.transform(shape.GetPrim(), position, scale, yaw)
        self.bind(shape.GetPrim(), material)
        return shape

    def cylinder(self, path, position, radius, height, material, axis="Z", scale=None):
        shape = self.UsdGeom.Cylinder.Define(self.stage, path)
        shape.CreateRadiusAttr(float(radius))
        shape.CreateHeightAttr(float(height))
        shape.CreateAxisAttr(axis)
        self.transform(shape.GetPrim(), position, scale)
        self.bind(shape.GetPrim(), material)
        return shape

    def mesh(self, path, points, counts, indices, material):
        shape = self.UsdGeom.Mesh.Define(self.stage, path)
        shape.CreateDoubleSidedAttr(True)
        shape.CreatePointsAttr([self.Gf.Vec3f(*point) for point in points])
        shape.CreateFaceVertexCountsAttr(counts)
        shape.CreateFaceVertexIndicesAttr(indices)
        shape.CreateSubdivisionSchemeAttr(self.UsdGeom.Tokens.none)
        self.bind(shape.GetPrim(), material)
        return shape

    def cone(self, path, center, radius, height, material):
        # Ten flat faces deliberately keep the tree's folded-paper silhouette.
        x, y, z = center
        sides = 10
        points = [(x, y, z + height)]
        points.extend((x + radius * math.cos(2 * math.pi * i / sides),
                       y + radius * math.sin(2 * math.pi * i / sides), z)
                      for i in range(sides))
        faces = []
        for i in range(sides):
            faces.extend((0, i + 1, (i + 1) % sides + 1))
        faces.extend(range(sides, 0, -1))
        return self.mesh(path, points, [3] * sides + [sides], faces, material)

    def star(self, path, center, radius):
        # Extruded five-point star in the YZ plane, facing the default +X camera.
        cx, cy, cz = center
        points = []
        for dx in (-0.009, 0.009):
            for i in range(10):
                angle = math.pi / 2 + i * math.pi / 5
                r = radius if i % 2 == 0 else radius * 0.44
                points.append((cx + dx, cy + math.cos(angle) * r,
                               cz + math.sin(angle) * r))
        # Fan triangles avoid asking renderers to triangulate a concave n-gon.
        points.extend(((cx - 0.009, cy, cz), (cx + 0.009, cy, cz)))
        faces, counts = [], []
        for i in range(10):
            j = (i + 1) % 10
            faces.extend((20, j, i, 21, i + 10, j + 10, i, j, j + 10, i + 10))
            counts.extend((3, 3, 4))
        return self.mesh(path, points, counts, faces, "Gold")

    def cord(self, path, points, width=0.0025):
        curve = self.UsdGeom.BasisCurves.Define(self.stage, path)
        curve.CreateTypeAttr(self.UsdGeom.Tokens.linear)
        curve.CreateWrapAttr(self.UsdGeom.Tokens.nonperiodic)
        curve.CreateCurveVertexCountsAttr([len(points)])
        curve.CreatePointsAttr([self.Gf.Vec3f(*point) for point in points])
        curve.CreateWidthsAttr([width])
        curve.SetWidthsInterpolation(self.UsdGeom.Tokens.constant)
        self.bind(curve.GetPrim(), "Cord")

    def tree(self, name, center, scale):
        path = THEME_ROOT + "/" + name
        tree = self.UsdGeom.Xform.Define(self.stage, path)
        self.transform(tree.GetPrim(), center, (scale,) * 3)
        self.cylinder(path + "/Trunk", (0, 0, 0.12), 0.045, 0.24, "Trunk")
        tiers = ((0.15, 0.29, 0.36), (0.36, 0.235, 0.32), (0.56, 0.17, 0.30))
        for index, (base, radius, height) in enumerate(tiers):
            self.cone(path + f"/Foliage{index}", (0, 0, base), radius, height,
                      "Pine" if index % 2 == 0 else "PineLight")
            self.cone(path + f"/SnowTip{index}", (0, 0, base + height * 0.70),
                      radius * 0.32, height * 0.33, "Snow")
            # A gently scalloped ring lies just outside each tier's lower edge.
            cord_points = []
            for sample in range(61):
                angle = 2 * math.pi * sample / 60 + index * 0.4
                z = base + 0.045 + 0.014 * math.cos(angle * 6)
                r = radius * (1 - (z - base) / height) + 0.008
                cord_points.append((r * math.cos(angle), r * math.sin(angle), z))
            self.cord(path + f"/LightCord{index}", cord_points)
            for bulb in range(12):
                self.sphere(path + f"/Bulb{index}_{bulb}", cord_points[bulb * 5],
                            0.008, "WarmBulb")
            for ornament in range(5):
                angle = 2 * math.pi * ornament / 5 + index * 0.8
                r = radius * 0.64 + 0.014
                self.sphere(path + f"/Ornament{index}_{ornament}",
                            (r * math.cos(angle), r * math.sin(angle), base + height * 0.36),
                            0.018 if index < 2 else 0.014,
                            "Red" if ornament % 2 == 0 else "Gold")
        self.star(path + "/TopStar", (0, 0, 0.90), 0.072)

    def ribbons(self, path, size, material, cylindrical=False, bow=True):
        sx, sy, sz = map(float, size)
        width = min(sx, sy) * 0.16
        thin = 0.0007
        if cylindrical:
            self.cylinder(path + "/WaistBand", (0, 0, 0), sx / 2 + thin / 2,
                          width, material)
            self.box(path + "/TopRibbonX", (0, 0, sz / 2 + thin / 2),
                     (sx * 0.98, width, thin), material)
            self.box(path + "/TopRibbonY", (0, 0, sz / 2 + thin),
                     (width, sy * 0.98, thin), material)
        else:
            self.box(path + "/RibbonX", (0, 0, 0),
                     (sx + thin, width, sz + thin), material)
            self.box(path + "/RibbonY", (0, 0, 0),
                     (width, sy + thin, sz + thin * 1.5), material)
        if bow:
            for side in (-1, 1):
                self.sphere(path + ("/BowLeft" if side < 0 else "/BowRight"),
                            (side * width * 0.50, 0, sz / 2 + width * 0.20),
                            width, material, (0.65, 0.34, 0.18), side * 25)
            self.sphere(path + "/BowKnot", (0, 0, sz / 2 + width * 0.2),
                        width * 0.25, material, (1.0, 0.8, 0.65))

    def parcel(self, name, position, size, color, ribbon, yaw):
        path = THEME_ROOT + "/Presents/" + name
        group = self.UsdGeom.Xform.Define(self.stage, path)
        self.transform(group.GetPrim(), position, yaw=yaw)
        self.box(path + "/Box", (0, 0, 0), size, color)
        self.ribbons(path, size, ribbon)

    def score_gift(self, path, position, box_material, ribbon_material, visible):
        """Flat gift icon on the table's +X fascia: box, cross ribbon and a small bow."""
        group = self.UsdGeom.Xform.Define(self.stage, path)
        self.transform(group.GetPrim(), position)
        if not visible:
            group.CreateVisibilityAttr(self.UsdGeom.Tokens.invisible)
        w, h, d = 0.07, 0.056, 0.006
        self.box(path + "/Box", (d / 2, 0, 0), (d, w, h), box_material)
        self.box(path + "/RibbonV", (d + 0.0006, 0, 0), (0.0012, 0.012, h), ribbon_material)
        self.box(path + "/RibbonH", (d + 0.0006, 0, 0), (0.0012, w, 0.012), ribbon_material)
        for side in (-1, 1):
            self.sphere(path + ("/BowLeft" if side < 0 else "/BowRight"),
                        (d / 2, side * 0.011, h / 2 + 0.006), 1.0, ribbon_material, (0.004, 0.012, 0.0065))
        self.sphere(path + "/BowKnot", (d / 2, 0, h / 2 + 0.004), 0.005, ribbon_material)

    def group(self, path, position=(0, 0, 0), yaw=None):
        group = self.UsdGeom.Xform.Define(self.stage, path)
        self.transform(group.GetPrim(), position, yaw=yaw)
        return path

    def annulus(self, path, radius_in, radius_out, z, material, segments=144):
        points, counts, faces = [], [], []
        for i in range(segments):
            angle = 2 * math.pi * i / segments
            c, s = math.cos(angle), math.sin(angle)
            points += [(radius_in * c, radius_in * s, z), (radius_out * c, radius_out * s, z)]
            j = (i + 1) % segments
            faces += [2 * i, 2 * i + 1, 2 * j + 1, 2 * j]
            counts.append(4)
        return self.mesh(path, points, counts, faces, material)

    def prism(self, path, depth, length, z0, rise, material):
        # Gable roof: ridge along local Y, slopes face local +X (front) and -X.
        d, l = depth / 2, length / 2
        points = [(-d, -l, z0), (d, -l, z0), (0, -l, z0 + rise),
                  (-d, l, z0), (d, l, z0), (0, l, z0 + rise)]
        faces = [0, 1, 2, 5, 4, 3, 1, 4, 5, 2, 0, 2, 5, 3, 0, 3, 4, 1]
        return self.mesh(path, points, [3, 3, 4, 4, 4], faces, material)

    def pine(self, path, position, scale, snowy=True):
        self.group(path, position)
        self.UsdGeom.Xformable(self.stage.GetPrimAtPath(path)).AddScaleOp().Set(self.Gf.Vec3f(scale, scale, scale))
        self.cylinder(path + "/Trunk", (0, 0, 0.06), 0.03, 0.12, "Trunk")
        for index, (base, radius, height) in enumerate(((0.08, 0.22, 0.30), (0.26, 0.17, 0.27), (0.43, 0.12, 0.25))):
            self.cone(path + f"/Foliage{index}", (0, 0, base), radius, height,
                      "Pine" if index % 2 == 0 else "PineLight")
            if snowy:
                self.cone(path + f"/Snow{index}", (0, 0, base + height * 0.66), radius * 0.36,
                          height * 0.36, "Snow")

    def house(self, name, angle_deg, radius, width, depth, wall, rise, wall_mat, roof_mat,
              windows=2, big=False, scale=1.3):
        """Cottage facing the village centre: front facade is local +X, width along local Y."""
        angle = math.radians(angle_deg)
        path = VILLAGE_ROOT + "/Houses/" + name
        self.transform(self.UsdGeom.Xform.Define(self.stage, path).GetPrim(),
                       (radius * math.cos(angle), radius * math.sin(angle), 0), (scale,) * 3, angle_deg + 180)
        if big:
            self.star(path + "/Star", (depth / 2 + 0.06, 0, wall + 0.12), 0.06)
        self.box(path + "/Walls", (0, 0, wall / 2), (depth, width, wall), wall_mat)
        self.box(path + "/Plinth", (0, 0, 0.012), (depth + 0.02, width + 0.02, 0.024), "DarkWood")
        overhang = 0.05
        self.prism(path + "/Roof", depth + 2 * overhang, width + 2 * overhang, wall - 0.01, rise, roof_mat)
        snow_depth = (depth + 2 * overhang) * 0.84
        self.prism(path + "/RoofSnow", snow_depth + 0.012, width + 2 * overhang + 0.016,
                   wall - 0.01 + rise * 0.16 + 0.012, rise * 0.84, "Snow")
        self.box(path + "/Chimney", (-depth * 0.18, width * 0.28, wall + rise * 0.75),
                 (0.07, 0.07, rise * 0.9), "WallRed" if wall_mat != "WallRed" else "WallCream")
        self.box(path + "/ChimneySnow", (-depth * 0.18, width * 0.28, wall + rise * 1.2 + 0.008),
                 (0.08, 0.08, 0.016), "Snow")
        front = depth / 2
        door_w, door_h = (0.16, 0.26) if big else (0.10, 0.19)
        self.box(path + "/Door", (front + 0.004, 0, door_h / 2 + 0.024), (0.008, door_w, door_h), "DarkWood")
        self.cylinder(path + "/Wreath", (front + 0.012, 0, door_h + 0.05), 0.032 if big else 0.026, 0.01,
                      "PineLight", axis="X")
        self.sphere(path + "/WreathBow", (front + 0.018, 0, door_h + 0.03), 0.010, "Red")
        win = 0.10 if big else 0.085
        slots = [(-1, 1)] if windows == 1 else [(-1, -1), (-1, 1)] if windows == 2 else \
            [(-1, -1), (-1, 1), (-0.5, -1), (-0.5, 1)]
        for index, (_, side) in enumerate(slots):
            y = side * (width / 2 - win * (0.9 if index < 2 else 2.4))
            z = wall * 0.58
            self.box(path + f"/Window{index}", (front + 0.003, y, z), (0.006, win, win * 1.15), "Window")
            self.box(path + f"/WindowBarH{index}", (front + 0.007, y, z), (0.004, win + 0.012, 0.008), "DarkWood")
            self.box(path + f"/WindowBarV{index}", (front + 0.007, y, z), (0.004, 0.008, win * 1.15 + 0.012),
                     "DarkWood")
            self.box(path + f"/WindowSill{index}", (front + 0.012, y, z - win * 0.62), (0.024, win + 0.03, 0.012),
                     "Snow")
        # Garland of warm bulbs under the front eave.
        for bulb in range(9 if big else 6):
            y = -width / 2 + width * (bulb + 0.5) / (9 if big else 6)
            self.sphere(path + f"/EaveBulb{bulb}", (front + overhang * 0.6, y, wall - 0.03 - 0.012 * (bulb % 2)),
                        0.009, "WarmBulb" if bulb % 3 else "Red")
        return path

    def lamp(self, name, position):
        path = self.group(VILLAGE_ROOT + "/Lamps/" + name, position)
        self.cylinder(path + "/Post", (0, 0, 0.19), 0.011, 0.38, "Iron")
        self.cylinder(path + "/Foot", (0, 0, 0.015), 0.03, 0.03, "Iron")
        self.sphere(path + "/Glow", (0, 0, 0.405), 0.03, "LampGlow")
        self.cone(path + "/Cap", (0, 0, 0.428), 0.042, 0.035, "Iron")
        self.sphere(path + "/CapSnow", (0, 0, 0.452), 0.022, "Snow", (1.0, 1.0, 0.45))

    def snowman(self, name, position, yaw):
        path = self.group(VILLAGE_ROOT + "/Snowmen/" + name, position, yaw)
        for index, (z, r) in enumerate(((0.07, 0.075), (0.18, 0.055), (0.265, 0.04))):
            self.sphere(path + f"/Ball{index}", (0, 0, z), r, "Snow")
        self.cylinder(path + "/HatBrim", (0, 0, 0.297), 0.042, 0.008, "Coal")
        self.cylinder(path + "/Hat", (0, 0, 0.33), 0.028, 0.06, "Coal")
        self.cylinder(path + "/HatBand", (0, 0, 0.307), 0.0285, 0.012, "Red")
        self.cylinder(path + "/Scarf", (0, 0, 0.228), 0.045, 0.02, "Red")
        self.sphere(path + "/ScarfTail", (0.03, 0.03, 0.2), 0.016, "Red", (0.6, 0.6, 1.8))
        self.sphere(path + "/Nose", (0.05, 0, 0.268), 0.01, "Carrot", (2.4, 1.0, 1.0))
        for side in (-1, 1):
            self.sphere(path + f"/Eye{side + 1}", (0.035, side * 0.015, 0.28), 0.005, "Coal")
        for index, z in enumerate((0.20, 0.17, 0.10, 0.06)):
            self.sphere(path + f"/Button{index}", (0.055 if z > 0.12 else 0.074, 0, z), 0.006, "Coal")

    def train_car(self, path, kind):
        """Toy train car centred on its own origin; local +X is the travel direction."""
        for index, (x, y) in enumerate(((0.065, 0.048), (0.065, -0.048), (-0.065, 0.048), (-0.065, -0.048))):
            self.cylinder(path + f"/Wheel{index}", (x, y, 0.024), 0.024, 0.014, "Iron", axis="Y")
            self.cylinder(path + f"/Hub{index}", (x, y * 1.16, 0.024), 0.01, 0.004, "Gold", axis="Y")
        self.box(path + "/Chassis", (0, 0, 0.052), (0.25, 0.11, 0.024), "Iron")
        if kind == "engine":
            self.cylinder(path + "/Boiler", (0.04, 0, 0.105), 0.046, 0.17, "Red", axis="X")
            for index, x in enumerate((-0.02, 0.06)):
                self.cylinder(path + f"/Band{index}", (x, 0, 0.105), 0.048, 0.012, "Gold", axis="X")
            self.cylinder(path + "/Smokebox", (0.128, 0, 0.105), 0.042, 0.016, "Iron", axis="X")
            self.sphere(path + "/Headlamp", (0.14, 0, 0.142), 0.013, "LampGlow")
            self.cylinder(path + "/Stack", (0.095, 0, 0.17), 0.016, 0.055, "Iron")
            self.cylinder(path + "/StackTop", (0.095, 0, 0.2), 0.024, 0.014, "Iron")
            self.sphere(path + "/Dome", (0.02, 0, 0.152), 0.022, "Gold")
            self.box(path + "/Cab", (-0.09, 0, 0.125), (0.085, 0.115, 0.12), "Green")
            self.box(path + "/CabRoof", (-0.09, 0, 0.19), (0.11, 0.135, 0.014), "Red")
            for side in (-1, 1):
                self.box(path + f"/CabWindow{side + 1}", (-0.085, side * 0.058, 0.145), (0.04, 0.003, 0.035),
                         "Window")
            self.box(path + "/Cowcatcher", (0.14, 0, 0.036), (0.03, 0.1, 0.02), "Gold", yaw=0)
        else:
            self.box(path + "/Floor", (0, 0, 0.07), (0.23, 0.11, 0.012), "Wood")
            for name, position, size in (("SideL", (0, 0.052, 0.095), (0.23, 0.008, 0.04)),
                                         ("SideR", (0, -0.052, 0.095), (0.23, 0.008, 0.04)),
                                         ("Front", (0.111, 0, 0.095), (0.008, 0.11, 0.04)),
                                         ("Back", (-0.111, 0, 0.095), (0.008, 0.11, 0.04))):
                self.box(path + "/" + name, position, size, "Green" if kind == "gifts" else "Red")
            if kind == "gifts":
                for index, (x, y, sx, sz, color, ribbon) in enumerate((
                        (-0.06, 0.0, 0.07, 0.07, "Red", "Gold"), (0.015, 0.012, 0.06, 0.055, "GiftGold", "Red"),
                        (0.075, -0.01, 0.05, 0.075, "Ivory", "Red"))):
                    group = self.group(path + f"/Gift{index}", (x, y, 0.076 + sz / 2), yaw=index * 14 - 10)
                    self.box(group + "/Box", (0, 0, 0), (sx, sx, sz), color)
                    self.ribbons(group, (sx, sx, sz), ribbon)
            else:
                self.pine(path + "/Tree", (0, 0, 0.07), 0.36)
        for side in (-1, 1):
            self.box(path + f"/Coupler{side + 1}", (side * 0.135, 0, 0.04), (0.03, 0.014, 0.01), "Iron")

    def village(self, center):
        cx, cy = center
        root = self.group(VILLAGE_ROOT, (cx, cy, 0))
        for name in ("Sleepers", "Houses", "Lamps", "Snowmen", "Trees", "Forest", "SnowMounds", "WorkshopGifts"):
            self.group(root + "/" + name)
        # Ring track: gravel bed, two rails and sleepers, all below 3 cm.
        self.annulus(root + "/TrackBed", TRACK_RADIUS - 0.09, TRACK_RADIUS + 0.09, 0.004, "TrackBed")
        for name, r in (("RailIn", TRACK_RADIUS - 0.048), ("RailOut", TRACK_RADIUS + 0.048)):
            self.annulus(root + "/" + name, r - 0.006, r + 0.006, 0.022, "Rail", 192)
        sleepers = int(2 * math.pi * TRACK_RADIUS / 0.11)
        for i in range(sleepers):
            angle = 360.0 * i / sleepers
            rad = math.radians(angle)
            self.box(root + f"/Sleepers/S{i}", (TRACK_RADIUS * math.cos(rad), TRACK_RADIUS * math.sin(rad), 0.01),
                     (0.15, 0.028, 0.012), "DarkWood", yaw=angle)
        # Train: the group spins about the village centre (animate_christmas_scene).
        train = self.UsdGeom.Xform.Define(self.stage, TRAIN_PATH)
        self.UsdGeom.Xformable(train).AddRotateZOp().Set(0.0)
        for index, kind in enumerate(("engine", "gifts", "tree", "gifts")):
            angle = 200.0 - index * 0.30 / TRACK_RADIUS * 180 / math.pi
            rad = math.radians(angle)
            car = self.group(TRAIN_PATH + f"/Car{index}",
                             (TRACK_RADIUS * math.cos(rad), TRACK_RADIUS * math.sin(rad), 0.022), angle + 90)
            self.train_car(car, kind)

        # Angle 0 points at the default game camera; 180 is straight behind the robot.
        # Houses (scale 1.3) start beyond CAMERA_CLEAR_RADIUS: the zoomed-out camera passes in front of them.
        houses = (("Workshop", 180, 5.50, 1.15, 0.6, 0.5, 0.34, "WallRed", "RoofGreen", 4),
                  ("CottageA", 148, 5.20, 0.62, 0.46, 0.40, 0.26, "WallCream", "RoofRed", 2),
                  ("CottageB", 212, 5.25, 0.66, 0.46, 0.38, 0.27, "WallBlue", "RoofRed", 2),
                  ("CottageC", 118, 5.30, 0.55, 0.44, 0.36, 0.24, "WallGreen", "RoofBrown", 1),
                  ("CottageD", 243, 5.25, 0.58, 0.44, 0.40, 0.25, "WallCream", "RoofGreen", 2),
                  ("CottageE", 85, 5.20, 0.64, 0.46, 0.38, 0.26, "WallRed", "RoofBrown", 2),
                  ("CottageF", 277, 5.20, 0.6, 0.46, 0.38, 0.26, "WallGreen", "RoofRed", 2),
                  ("CottageG", 45, 5.30, 0.6, 0.44, 0.37, 0.25, "WallBlue", "RoofBrown", 2),
                  ("CottageH", 317, 5.30, 0.62, 0.46, 0.39, 0.26, "WallCream", "RoofGreen", 1))
        for name, angle, radius, width, depth, wall, rise, wall_mat, roof_mat, windows in houses:
            self.house(name, angle, radius, width, depth, wall, rise, wall_mat, roof_mat, windows,
                       big=name == "Workshop")
        spots = [(radius * math.cos(math.radians(angle)), radius * math.sin(math.radians(angle)), width * 0.8)
                 for _, angle, radius, width, *_ in houses]

        for index in range(12):
            rad = math.radians(15 + index * 30)
            self.lamp(f"Lamp{index}", (2.62 * math.cos(rad), 2.62 * math.sin(rad), 0))
        for name, angle, radius, yaw in (("Left", 160, 3.1, -20), ("Right", 196, 3.15, 20), ("Front", 20, 3.1, 200)):
            rad = math.radians(angle)
            self.snowman(name, (radius * math.cos(rad), radius * math.sin(rad), 0), yaw)
        # Small decorated trees between cottages, then the forest beyond them.
        for index, angle in enumerate((133, 228, 101, 260, 65, 297)):
            rad = math.radians(angle)
            self.tree(f"Village/Trees/Lit{index}", (4.85 * math.cos(rad), 4.85 * math.sin(rad), 0), 0.75)
        pond = math.radians(-58)
        self.cylinder(root + "/Pond", (2.95 * math.cos(pond), 2.95 * math.sin(pond), 0.003), 0.42, 0.006, "Ice",
                      scale=(1.0, 0.62, 1.0))
        rng = random.Random(11)
        placed = 0
        while placed < 110:
            radius = rng.uniform(6.0, 12.0)
            angle = rng.uniform(0, 2 * math.pi)
            x, y = radius * math.cos(angle), radius * math.sin(angle)
            if any(math.hypot(x - hx, y - hy) < keep + 0.35 for hx, hy, keep in spots):
                continue
            self.pine(root + f"/Forest/Pine{placed}", (x, y, 0), rng.uniform(0.9, 2.1), snowy=rng.random() < 0.8)
            spots.append((x, y, 0.15))
            placed += 1
        for index in range(36):
            radius = rng.uniform(2.75, 12.0)
            angle = rng.uniform(0, 2 * math.pi)
            self.sphere(root + f"/SnowMounds/M{index}", (radius * math.cos(angle), radius * math.sin(angle), 0),
                        1.0, "Snow", (rng.uniform(0.2, 0.6), rng.uniform(0.15, 0.4), rng.uniform(0.03, 0.09)),
                        rng.uniform(0, 180))
        for index, (angle, radius) in enumerate(((171, 4.6), (189, 4.65), (176, 4.4))):
            rad = math.radians(angle)
            group = self.group(root + f"/WorkshopGifts/Gift{index}",
                               (radius * math.cos(rad), radius * math.sin(rad), 0.05 + 0.01 * index), 20 * index)
            size = (0.1 + 0.02 * index, 0.1, 0.1 + 0.02 * index)
            self.box(group + "/Box", (0, 0, 0), size, ("Red", "Green", "GiftGold")[index])
            self.ribbons(group, size, ("Gold", "Red", "Red")[index])

    def floor(self, path, half=25.0):
        """Old-town plank floor over the whole ground plane (render only; the plane keeps its collider)."""
        material = self.UsdShade.Material.Define(self.stage, THEME_ROOT + "/Materials/WoodFloor")
        types = self.Sdf.ValueTypeNames
        reader = self.UsdShade.Shader.Define(self.stage, THEME_ROOT + "/Materials/WoodFloor/St")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", types.String).Set("st")
        texture = self.UsdShade.Shader.Define(self.stage, THEME_ROOT + "/Materials/WoodFloor/Planks")
        texture.CreateIdAttr("UsdUVTexture")
        image = FLOOR_FILE if os.path.isfile(FLOOR_FILE) else write_floor_texture()
        texture.CreateInput("file", types.Asset).Set(self.Sdf.AssetPath(image))
        texture.CreateInput("sourceColorSpace", types.Token).Set("sRGB")
        for wrap in ("wrapS", "wrapT"):
            texture.CreateInput(wrap, types.Token).Set("repeat")
        texture.CreateInput("st", types.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        texture.CreateOutput("rgb", types.Float3)
        surface = self.UsdShade.Shader.Define(self.stage, THEME_ROOT + "/Materials/WoodFloor/Surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        surface.CreateInput("diffuseColor", types.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
        surface.CreateInput("roughness", types.Float).Set(0.72)
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        self.materials["WoodFloor"] = material

        mesh = self.mesh(path, [(-half, -half, 0.0008), (half, -half, 0.0008), (half, half, 0.0008),
                                (-half, half, 0.0008)], [4], [0, 1, 2, 3], "WoodFloor")
        repeat = 2 * half / FLOOR_TILE
        st = self.UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", types.TexCoord2fArray,
                                                         self.UsdGeom.Tokens.vertex)
        st.Set([(0, 0), (repeat, 0), (repeat, repeat), (0, repeat)])

    def sky(self):
        light = self.UsdLux.DomeLight.Define(self.stage, THEME_ROOT + "/Sky")
        sky = SKY_FILE if os.path.isfile(SKY_FILE) else write_sky_texture()
        light.CreateTextureFileAttr(self.Sdf.AssetPath(sky))
        light.CreateTextureFormatAttr(self.UsdLux.Tokens.latlong)
        light.CreateIntensityAttr(1000.0)

    def build(self, table, goal, objects):
        self.bind_existing("/World/GroundPlane/CollisionMesh", "Snow")
        self.bind_existing("/World/mm_gripper/table", "Table")
        self.bind_existing("/World/mm_gripper/goal", "BasketFloor")
        for name in ("wall_xn", "wall_xp", "wall_yn", "wall_yp"):
            self.bind_existing("/World/mm_gripper/basket/" + name, "Ivory")

        # Only the existing key light is softened: no new real lights or sky.
        prim = self.stage.GetPrimAtPath("/Environment/defaultLight")
        if prim.IsValid() and prim.IsA(self.UsdLux.DistantLight):
            key = self.UsdLux.DistantLight(prim)
            intensity = key.GetIntensityAttr().Get()
            if intensity is not None:
                key.CreateIntensityAttr(min(float(intensity), 2200.0))
            key.CreateColorAttr(self.Gf.Vec3f(1.0, 0.91, 0.80))
            key.CreateEnableColorTemperatureAttr(False)
            key.CreateAngleAttr(2.0)

        self.cylinder(THEME_ROOT + "/SnowBase", (0.0, 0.0, -0.009), 1.50, 0.022, "Snow")
        for index, (x, y, sx, sy, sz) in enumerate((
            (-0.37, 0.74, 0.47, 0.38, 0.085),
            (-0.36, -0.75, 0.39, 0.32, 0.065),
            (-0.68, 0.18, 0.35, 0.42, 0.045),
        )):
            self.sphere(THEME_ROOT + f"/Snowdrift{index}", (x, y, 0), 1.0,
                        "Snow", (sx, sy, sz))
        # Keep its star inside the default 18 mm / 15-degree gameplay camera.
        self.tree("MainTree", (-0.15, 0.78, 0.025), 0.74)
        self.tree("SmallTree", (-0.22, -0.76, 0.02), 0.66)
        self.parcel("RedPresent", (-0.01, 0.54, 0.08), (0.16, 0.14, 0.15), "Red", "Gold", -12)
        self.parcel("IvoryPresent", (-0.27, 0.47, 0.065), (0.12, 0.12, 0.12), "Ivory", "Red", 15)
        self.parcel("GreenPresent", (-0.05, -0.61, 0.065), (0.15, 0.13, 0.12), "Green", "Gold", 8)
        self.parcel("GoldPresent", (-0.24, -0.49, 0.055), (0.10, 0.11, 0.10), "GiftGold", "Red", -15)
        center = ((float(table["min"][0]) + float(table["max"][0])) / 2,
                  (float(table["min"][1]) + float(table["max"][1])) / 2)
        self.floor(THEME_ROOT + "/WoodFloor")
        self.village(center)
        self.sky()

        # Inlay sits on the table's vertical fascia, below the collision top.
        lo, hi = table["min"], table["max"]
        z = float(table["z"]) - 0.022
        self.box(THEME_ROOT + "/TableGoldFront", (float(hi[0]) + 0.0008, (lo[1] + hi[1]) / 2, z),
                 (0.0015, float(hi[1] - lo[1]) - 0.02, 0.004), "Gold")
        for index, y in enumerate((float(lo[1]) - 0.0008, float(hi[1]) + 0.0008)):
            self.box(THEME_ROOT + f"/TableGoldSide{index}", ((lo[0] + hi[0]) / 2, y, z),
                     (float(hi[0] - lo[0]) - 0.02, 0.0015, 0.004), "Gold")

        # Score board on the front fascia, under the gold inlay: one dim gift per object,
        # left to right on screen (+Y), lit by show_score() while that object is in the basket.
        spacing = 0.14
        for index, obj in enumerate(objects):
            y = (lo[1] + hi[1]) / 2 + (index - (len(objects) - 1) / 2) * spacing
            position = (float(hi[0]), float(y), float(table["z"]) * 0.39)
            path = f"{SCORE_ROOT}/Gift{index}"
            self.group(path)
            self.score_gift(path + "/Off", position, "ScoreDark", "ScoreDarkRibbon", True)
            lit = "ScoreLit_" + obj["name"] if obj["name"] in OBJECT_COLORS else "Gold"
            self.score_gift(path + "/On", position, lit, "ScoreLitRibbon", False)

        # A tiny gold star on the outer basket face stays below the top rim.
        cx, cy = map(float, goal["center"])
        self.star(THEME_ROOT + "/BasketStar",
                  (cx + float(goal["half"]) + float(goal["wall"]) + 0.010,
                   cy, float(table["z"]) + float(goal["height"]) * 0.5), 0.018)

        for obj in objects:
            prim = self.stage.GetPrimAtPath(obj["path"])
            if not prim.IsValid():
                continue
            material = {"cube": "Red", "cylinder": "GiftGold", "bar": "Green"}.get(obj["name"])
            if material is not None:
                self.bind(prim, material)
            path = str(prim.GetPath()) + "/christmas_ribbons"
            group = self.UsdGeom.Xform.Define(self.stage, path)
            cylindrical = obj["shape"] == "cylinder"
            if not cylindrical:
                # Cube geometry is size=1; the root parent carries metre scale.
                # Cancel that scale only on our child, retaining parent motion.
                self.UsdGeom.Xformable(group).AddScaleOp().Set(
                    self.Gf.Vec3f(*(1.0 / float(dimension) for dimension in obj["size"])))
            self.ribbons(path, obj["size"], "Red" if cylindrical else "Gold",
                         cylindrical=cylindrical, bow=False)
