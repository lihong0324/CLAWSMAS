"""Reversible, render-only Christmas dressing for the gripper workshop.

Importing the palette needs neither Isaac Sim nor USD. Call the builders while
the simulation is stopped. All authored opinions live in one disposable session
sublayer, including bindings on existing geometry and the existing key light.
"""

import math


TABLE_COLOR = (0.035, 0.115, 0.082)
BASKET_COLOR = (0.83, 0.75, 0.57)
BASKET_FLOOR_COLOR = (0.66, 0.48, 0.25)
OBJECT_COLORS = {
    "cube": (0.64, 0.035, 0.055),
    "cylinder": (0.90, 0.58, 0.12),
    "bar": (0.045, 0.32, 0.16),
}

THEME_ROOT = "/World/mm_gripper_christmas"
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
        ):
            self.materials[name] = self.material(name, color, roughness, metallic, glow)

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

    def cylinder(self, path, position, radius, height, material):
        shape = self.UsdGeom.Cylinder.Define(self.stage, path)
        shape.CreateRadiusAttr(float(radius))
        shape.CreateHeightAttr(float(height))
        shape.CreateAxisAttr(self.UsdGeom.Tokens.z)
        self.transform(shape.GetPrim(), position)
        self.bind(shape.GetPrim(), material)
        return shape

    def mesh(self, path, points, counts, indices, material):
        shape = self.UsdGeom.Mesh.Define(self.stage, path)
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

        # Inlay sits on the table's vertical fascia, below the collision top.
        lo, hi = table["min"], table["max"]
        z = float(table["z"]) - 0.022
        self.box(THEME_ROOT + "/TableGoldFront", (float(hi[0]) + 0.0008, (lo[1] + hi[1]) / 2, z),
                 (0.0015, float(hi[1] - lo[1]) - 0.02, 0.004), "Gold")
        for index, y in enumerate((float(lo[1]) - 0.0008, float(hi[1]) + 0.0008)):
            self.box(THEME_ROOT + f"/TableGoldSide{index}", ((lo[0] + hi[0]) / 2, y, z),
                     (float(hi[0] - lo[0]) - 0.02, 0.0015, 0.004), "Gold")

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
