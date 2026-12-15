"""Real OpenUSD checks; optional locally: pip install usd-core (no Isaac needed)."""
import importlib.util
import math
from pathlib import Path
import sys

import pytest

pytest.importorskip("pxr", reason="Install usd-core to validate the authored Christmas USD layer")
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

MODULE = Path(__file__).resolve().parents[1] / "python/mm_gripper/christmas_scene.py"
spec = importlib.util.spec_from_file_location("mm_test_christmas_scene", MODULE)
theme = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = theme
spec.loader.exec_module(theme)


@pytest.fixture
def scene():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/mm_gripper")
    mat = UsdShade.Material.Define(stage, "/World/PhysicsMaterial")
    UsdPhysics.MaterialAPI.Apply(mat.GetPrim()).CreateStaticFrictionAttr(1.5)
    table = {"min": (.28, -.42, 0), "max": (.72, .42, .12), "z": .12}
    goal = {"center": (.42, -.28), "half": .11, "wall": .012, "height": .06}
    objects = [dict(name="cube", shape="box", size=(.081, .081, .081), xy=(.48, .06)),
               dict(name="cylinder", shape="cylinder", size=(.081, .081, .099), xy=(.60, .24)),
               dict(name="bar", shape="box", size=(.054, .144, .054), xy=(.37, .25))]
    for obj in objects:
        obj["path"] = "/World/mm_gripper/" + obj["name"]
        obj["color"] = theme.OBJECT_COLORS[obj["name"]]
        if obj["shape"] == "cylinder":
            geom = UsdGeom.Cylinder.Define(stage, obj["path"])
            geom.CreateRadiusAttr(obj["size"][0] / 2)
            geom.CreateHeightAttr(obj["size"][2])
        else:
            geom = UsdGeom.Cube.Define(stage, obj["path"])
            geom.CreateSizeAttr(1)
        xf = UsdGeom.Xformable(geom)
        xf.AddTranslateOp().Set(Gf.Vec3d(*obj["xy"], .12 + obj["size"][2] / 2))
        xf.AddRotateZOp().Set(30)
        if obj["shape"] != "cylinder":
            xf.AddScaleOp().Set(Gf.Vec3f(*obj["size"]))
        UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(geom.GetPrim())
        UsdPhysics.MassAPI.Apply(geom.GetPrim()).CreateMassAttr(.04)
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat, materialPurpose="physics")
    for path in ("table", "goal", "basket/wall_xn", "basket/wall_xp", "basket/wall_yn", "basket/wall_yp"):
        UsdGeom.Cube.Define(stage, "/World/mm_gripper/" + path)
    floor = UsdGeom.Mesh.Define(stage, "/World/GroundPlane/CollisionMesh")
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    UsdLux.DistantLight.Define(stage, "/Environment/defaultLight").CreateIntensityAttr(3000)
    unrelated = Sdf.Layer.CreateAnonymous("unrelated.usda")
    stage.GetSessionLayer().subLayerPaths.append(unrelated.identifier)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.GetPrimAtPath(objects[0]["path"]).CreateAttribute("test:keep", Sdf.ValueTypeNames.String).Set("keep")
    yield stage, table, goal, objects
    theme.clear_christmas_scene(stage)


def physics_snapshot(stage):
    result = {}
    for prim in stage.Traverse():
        fields = {a.GetName(): repr(a.Get()) for a in prim.GetAttributes()
                  if a.GetName().startswith(("physics:", "physx", "xformOp", "drive:", "limit:"))
                  or a.GetName() in ("size", "radius", "height", "points")}
        rel = prim.GetRelationship("material:binding:physics")
        if rel:
            fields["material:binding:physics"] = repr(rel.GetTargets())
        fields["physics_apis"] = tuple(a for a in prim.GetAppliedSchemas() if "Physics" in a or "Physx" in a)
        result[str(prim.GetPath())] = fields
    return result


def test_theme_preserves_physics_object_transforms_and_root_layer(scene):
    stage, table, goal, objects = scene
    before = physics_snapshot(stage)
    root = stage.GetRootLayer().ExportToString()
    target = stage.GetEditTarget().GetLayer()
    theme.apply_christmas_scene(stage, table, goal, objects)
    assert stage.GetRootLayer().ExportToString() == root
    assert stage.GetEditTarget().GetLayer() == target
    after = physics_snapshot(stage)
    for path in before:
        assert after[path] == before[path], path
    added = [p for p in stage.Traverse() if str(p.GetPath()) not in before]
    assert len(added) > 30, "Expected an authored scene, not just palette constants"
    assert all(not p.HasAPI(UsdPhysics.CollisionAPI) and not p.HasAPI(UsdPhysics.RigidBodyAPI)
               and not p.HasAPI(UsdPhysics.MassAPI) for p in added)
    for obj in objects:
        assert stage.GetPrimAtPath(obj["path"] + "/christmas_ribbons")


def test_theme_is_repeatable_and_clears_only_its_layer(scene):
    stage, table, goal, objects = scene
    before = stage.Flatten().ExportToString()
    sublayers = list(stage.GetSessionLayer().subLayerPaths)
    theme.apply_christmas_scene(stage, table, goal, objects)
    paths = {str(p.GetPath()) for p in stage.Traverse()}
    theme.apply_christmas_scene(stage, table, goal, objects)
    assert {str(p.GetPath()) for p in stage.Traverse()} == paths
    assert len(stage.GetSessionLayer().subLayerPaths) == len(sublayers) + 1
    theme.clear_christmas_scene(stage)
    theme.clear_christmas_scene(stage)
    assert list(stage.GetSessionLayer().subLayerPaths) == sublayers
    assert stage.Flatten().ExportToString() == before


def test_ribbons_inherit_live_object_motion_without_overriding_it(scene):
    stage, table, goal, objects = scene
    theme.apply_christmas_scene(stage, table, goal, objects)
    for obj in objects:
        ribbon = stage.GetPrimAtPath(obj["path"] + "/christmas_ribbons")
        before = UsdGeom.XformCache().GetLocalToWorldTransform(ribbon).ExtractTranslation()
        parent = stage.GetPrimAtPath(obj["path"])
        attr = parent.GetAttribute("xformOp:translate")
        attr.Set(attr.Get() + Gf.Vec3d(.1, -.2, .3))
        after = UsdGeom.XformCache().GetLocalToWorldTransform(ribbon).ExtractTranslation()
        assert tuple(after - before) == pytest.approx((.1, -.2, .3))
        assert parent.GetAttribute("xformOp:translate").GetPropertyStack()[0].layer == stage.GetRootLayer()


def test_tree_stars_fit_default_game_camera_with_top_margin(scene):
    stage, table, goal, objects = scene
    theme.apply_christmas_scene(stage, table, goal, objects)
    target = Gf.Vec3d(.54, 0, .39)                        # 桌面上方 27 cm，仰角 10°、距離 1.8 m
    elevation = math.radians(10)
    eye = target + Gf.Vec3d(1.8 * math.cos(elevation), 0, 1.8 * math.sin(elevation))
    view = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1))
    half_width = 20.955 / (2 * 18.0)  # game camera aperture / focal length
    half_height = half_width * 9 / 16
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    for tree in ("MainTree", "SmallTree"):
        bounds = cache.ComputeWorldBound(stage.GetPrimAtPath(theme.THEME_ROOT + f"/{tree}/TopStar")).ComputeAlignedBox()
        lo, hi = bounds.GetMin(), bounds.GetMax()
        for x in (lo[0], hi[0]):
            for y in (lo[1], hi[1]):
                for z in (lo[2], hi[2]):
                    camera = view.Transform(Gf.Vec3d(x, y, z))
                    assert camera[2] < 0
                    assert abs(camera[0] / -camera[2] / half_width) < .97
                    assert abs(camera[1] / -camera[2] / half_height) < .97


def test_village_stays_below_every_orbit_camera_and_has_no_physics(scene):
    stage, table, goal, objects = scene
    theme.apply_christmas_scene(stage, table, goal, objects)
    village = stage.GetPrimAtPath(theme.VILLAGE_ROOT)
    assert village and stage.GetPrimAtPath(theme.TRAIN_PATH)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    center = Gf.Vec2d(.5, 0)
    gprims = [p for p in Usd.PrimRange(village) if p.IsA(UsdGeom.Gprim)]
    assert 4.5 * math.cos(math.radians(8)) < theme.CAMERA_CLEAR_RADIUS - .1   # MY_ORBIT_DIST_RANGE 最遠 4.5 m
    assert len(gprims) > 300
    for prim in gprims:
        assert not prim.HasAPI(UsdPhysics.CollisionAPI) and not prim.HasAPI(UsdPhysics.RigidBodyAPI)
        bound = cache.ComputeWorldBound(prim)
        hi = bound.ComputeAlignedBox().GetMax()
        # Nearest horizontal distance from the orbit centre, sampled on the oriented (rotated house) box.
        lo_l, hi_l = bound.GetRange().GetMin(), bound.GetRange().GetMax()
        matrix = bound.GetMatrix()
        reach = min(math.hypot(*(matrix.Transform(Gf.Vec3d(lo_l[0] + (hi_l[0] - lo_l[0]) * i / 4,
                                                             lo_l[1] + (hi_l[1] - lo_l[1]) * j / 4, lo_l[2]))
                                 - Gf.Vec3d(center[0], center[1], 0))[:2])
                    for i in range(5) for j in range(5))
        if reach < theme.CAMERA_CLEAR_RADIUS:   # the orbit camera (up to 4.5 m, 8 degrees up) passes above it
            camera_z = .29 + reach * math.tan(math.radians(8))
            assert hi[2] < camera_z - .15, prim.GetPath()


def test_train_animation_writes_only_the_theme_layer(scene):
    stage, table, goal, objects = scene
    layer = theme.apply_christmas_scene(stage, table, goal, objects)
    root = stage.GetRootLayer().ExportToString()
    assert theme.animate_christmas_scene(stage, 10.0)
    attr = stage.GetPrimAtPath(theme.TRAIN_PATH).GetAttribute("xformOp:rotateZ")
    assert attr.Get() == pytest.approx(10.0 * theme.TRAIN_SPEED_DEG % 360)
    assert attr.GetPropertyStack()[0].layer == layer
    assert stage.GetRootLayer().ExportToString() == root
    theme.clear_christmas_scene(stage)
    assert not theme.animate_christmas_scene(stage, 11.0)


def test_score_gifts_on_table_front_light_up_only_in_the_theme_layer(scene):
    stage, table, goal, objects = scene
    layer = theme.apply_christmas_scene(stage, table, goal, objects)
    root = stage.GetRootLayer().ExportToString()

    def lit():
        out = []
        for i in range(len(objects)):
            on = UsdGeom.Imageable(stage.GetPrimAtPath(f"{theme.SCORE_ROOT}/Gift{i}/On")).ComputeVisibility()
            off = UsdGeom.Imageable(stage.GetPrimAtPath(f"{theme.SCORE_ROOT}/Gift{i}/Off")).ComputeVisibility()
            assert (on == UsdGeom.Tokens.invisible) != (off == UsdGeom.Tokens.invisible)
            out.append(on != UsdGeom.Tokens.invisible)
        return out

    assert lit() == [False] * len(objects)
    for i in range(len(objects)):          # on the front fascia, below the table top, left to right on screen
        box = UsdGeom.Imageable(stage.GetPrimAtPath(f"{theme.SCORE_ROOT}/Gift{i}/Off/Box"))
        bound = box.ComputeWorldBound(Usd.TimeCode.Default(), UsdGeom.Tokens.default_).ComputeAlignedRange()
        assert bound.GetMin()[0] >= table["max"][0] - 1e-6 and bound.GetMax()[2] < table["z"]
        assert bound.GetMin()[1] > table["min"][1] and bound.GetMax()[1] < table["max"][1]
    assert theme.show_score(stage, {1}, len(objects))
    assert lit() == [i == 1 for i in range(len(objects))]
    attr = UsdGeom.Imageable(stage.GetPrimAtPath(f"{theme.SCORE_ROOT}/Gift1/On")).GetVisibilityAttr()
    assert attr.GetPropertyStack()[0].layer == layer
    assert stage.GetRootLayer().ExportToString() == root
    assert theme.show_score(stage, set(), len(objects))
    assert lit() == [False] * len(objects)


def test_sky_dome_and_wood_floor_use_valid_painted_textures(scene, tmp_path):
    stage, table, goal, objects = scene
    theme.apply_christmas_scene(stage, table, goal, objects)
    dome = UsdLux.DomeLight(stage.GetPrimAtPath(theme.THEME_ROOT + "/Sky"))
    path = dome.GetTextureFileAttr().Get().path
    assert Path(path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    small = theme.write_sky_texture(str(tmp_path / "sky.png"), width=256)
    data = Path(small).read_bytes()
    assert data[12:16] == b"IHDR" and int.from_bytes(data[16:20], "big") == 256
    floor = Path(theme.write_floor_texture(str(tmp_path / "floor.png"), size=200)).read_bytes()
    assert int.from_bytes(floor[16:20], "big") == 200
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(theme.THEME_ROOT + "/WoodFloor"))
    assert UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get()[2] == Gf.Vec2f(50 / theme.FLOOR_TILE, 50 / theme.FLOOR_TILE)
    assert not mesh.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
