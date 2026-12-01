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
    target = Gf.Vec3d(.5, 0, .24)
    elevation = math.radians(15)
    eye = target + Gf.Vec3d(1.6 * math.cos(elevation), 0, 1.6 * math.sin(elevation))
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
