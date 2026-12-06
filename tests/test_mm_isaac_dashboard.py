"""Offline checks for presentation values and an uncropped camera layout."""

from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "mm_gripper"))
from isaac_dashboard import IsaacDashboard, dashboard_layout, dashboard_state, gripper_openness


class DashboardStateTests(unittest.TestCase):
    def test_score_counts_objects_in_basket_out_of_every_scene_object(self):
        shared = {
            "my": {"game": {"score": 2, "scored": {0, 2}}, "cmd": {"paused": False}},
            "MY_OBJECTS": [
                {"name": "cube", "color": (0.851, 0.353, 0.290)},
                {"name": "cylinder", "color": (0.925, 0.729, 0.235)},
                {"name": "bar", "color": (0.243, 0.553, 0.784)},
            ],
        }
        state = dashboard_state(shared, {"A": .1, "B": .2, "C": .3})
        self.assertEqual(state.score, 2)
        self.assertEqual(state.placed_text, "已放入 2 / 3 件")
        self.assertEqual(state.scored, ("方塊", "長條"))
        self.assertEqual([o.name for o in state.objects], ["方塊", "圓柱", "長條"])
        self.assertEqual(state.objects[0].color, (0.851, 0.353, 0.290))
        self.assertEqual(state.openness_percent, 80)
        self.assertEqual(state.active_segments, 8)
        shared["my"]["game"].update(score=0, scored=set())
        self.assertEqual(dashboard_state(shared, {}).placed_text, "已放入 0 / 3 件")

    def test_round_clock_and_result(self):
        game = {"state": "practice", "duration": 60.0, "elapsed": 0.0}
        shared = {"my": {"game": game, "cmd": {}}, "MY_OBJECTS": []}
        state = dashboard_state(shared, {})
        self.assertEqual((state.clock_label, state.clock_text, state.urgent), ("練習中", "—", False))
        game.update(state="playing", elapsed=50.4)
        state = dashboard_state(shared, {})
        self.assertEqual((state.clock_label, state.clock_text, state.urgent), ("剩餘時間", "0:10", True))
        game.update(state="finished", elapsed=60.0, result={"reason": "time", "score": 1, "total": 3})
        state = dashboard_state(shared, {})
        self.assertEqual((state.clock_label, state.clock_text, state.urgent), ("本局結束", "0:00", False))
        self.assertEqual(state.result["score"], 1)

    def test_openness_comes_from_measured_joints_and_clamps_overclose(self):
        shared = {"my": {"grip_cmd": {"A": [0, 0]}, "game": {"score": 1}}}
        self.assertEqual(dashboard_state(shared, {"A": 1.2, "B": 1.2, "C": 1.2}).openness_percent, 0)
        self.assertEqual(gripper_openness({"A": -.2, "B": 0, "C": 0}), 1.0)
        self.assertAlmostEqual(gripper_openness({"A": 0, "B": .5, "C": 1}), .5)

    def test_incomplete_or_invalid_measurement_is_unknown_not_fully_open(self):
        for measurement in ({}, {"A": .2}, {"A": 0, "B": 0, "C": float("nan")},
                            {"A": 0, "B": 0, "C": float("inf")},
                            {"A": 0, "B": 0, "C": None}):
            with self.subTest(measurement=measurement):
                state = dashboard_state({}, measurement)
                self.assertIsNone(state.openness_percent)
                self.assertEqual(state.gripper_text, "待測量")
                self.assertEqual(state.active_segments, 0)

    def test_tutorial_step_only_while_gesture_side_is_sending(self):
        tut = {"index": 4, "total": 8, "title": "握拳，把物體夾起來", "hint": "物體變成橘色框 = 夾住了", "done": False}
        my = {"tutorial": tut, "cmd_t": time.monotonic(), "cmd": {}}
        self.assertEqual(dashboard_state({"my": my}, {}).tutorial, tut)
        my["cmd_t"] = time.monotonic() - 5.0                          # 手勢端關掉了：不要一直掛著舊的教學
        self.assertIsNone(dashboard_state({"my": my}, {}).tutorial)
        my.update(cmd_t=time.monotonic(), tutorial={"title": "缺欄位"})
        self.assertIsNone(dashboard_state({"my": my}, {}).tutorial)
        my["tutorial"] = None
        self.assertIsNone(dashboard_state({"my": my}, {}).tutorial)

    def test_ready_card_only_while_gesture_side_waits_to_start(self):
        my = {"stage": "ready", "cmd_t": time.monotonic(), "cmd": {}}
        self.assertTrue(dashboard_state({"my": my}, {}).ready)
        my["stage"] = "play"
        self.assertFalse(dashboard_state({"my": my}, {}).ready)
        my.update(stage="ready", cmd_t=time.monotonic() - 5.0)
        self.assertFalse(dashboard_state({"my": my}, {}).ready)

    def test_pause_and_unknown_object_names_remain_truthful(self):
        state = dashboard_state({
            "my": {"cmd": {"paused": True}},
            "MY_OBJECTS": [{"name": "test object", "color": (.2, .4, .6)}],
        }, {})
        self.assertEqual(state.mode_text, "已暫停")
        self.assertEqual(state.objects[0].name, "test object")


class DashboardLayoutTests(unittest.TestCase):
    def test_reference_chrome_proportions(self):
        layout = dashboard_layout(1920, 1080)
        self.assertEqual((layout.header_height, layout.footer_height), (88, 112))
        self.assertEqual(layout.line, 2)

    def test_resize_fits_entire_16_by_9_scene_in_the_window_under_the_chrome(self):
        for width, height in ((1920, 1080), (1280, 720), (2560, 1080), (1080, 1920), (800, 600)):
            with self.subTest(width=width, height=height):
                layout = dashboard_layout(width, height)
                self.assertAlmostEqual(layout.viewport_width / layout.viewport_height, 16 / 9)
                self.assertLessEqual(layout.viewport_width, width)
                self.assertLessEqual(layout.viewport_height, height)
                self.assertAlmostEqual(layout.viewport_width + 2 * layout.side_padding, width)
                self.assertAlmostEqual(layout.viewport_height + 2 * layout.vertical_padding, height)
                self.assertAlmostEqual(layout.header_height + layout.footer_height
                                       + layout.scene_height + 2 * layout.line, height)
        full = dashboard_layout(1920, 1080)                 # 16:9 screen: no blank margins at all
        self.assertEqual((full.viewport_width, full.viewport_height), (1920, 1080))

    def test_resize_uses_pixel_lengths_for_widget_setters_but_numbers_for_window(self):
        # Kit constructor kwargs accept floats, but Widget.width/height setters
        # require omni.ui.Length. Reproduce that specific native API contract.
        class Pixel:
            def __init__(self, value):
                self.value = value

        class StrictWidget:
            def __setattr__(self, key, value):
                if key in ("width", "height") and not isinstance(value, Pixel):
                    raise TypeError("Widget dimension requires omni.ui.Length")
                object.__setattr__(self, key, value)

            def rebuild(self):
                pass

        dashboard = IsaacDashboard.__new__(IsaacDashboard)
        dashboard._ui = SimpleNamespace(Pixel=Pixel)
        dashboard._app_window = SimpleNamespace(get_ui_scale=lambda: 2,
                                                 get_width=lambda: 2560,
                                                 get_height=lambda: 1440)
        dashboard._window = SimpleNamespace()
        dashboard._viewport = SimpleNamespace(viewport_api=SimpleNamespace())
        dashboard._size = None
        for name in ("_header", "_footer", "_top_rule", "_bottom_rule", "_top_pad",
                     "_bottom_pad", "_left_pad", "_right_pad", "_viewport_frame"):
            setattr(dashboard, name, StrictWidget())
        dashboard._resize()
        self.assertEqual((dashboard._window.width, dashboard._window.height), (1280, 720))
        self.assertAlmostEqual(dashboard._header.height.value, 720 * 88 / 1080)
        self.assertAlmostEqual(dashboard._viewport_frame.width.value /
                               dashboard._viewport_frame.height.value, 16 / 9)
        width, height = dashboard._viewport.viewport_api.resolution
        self.assertEqual(width / height, 16 / 9)
        self.assertGreater(height, dashboard._viewport_frame.height.value)


if __name__ == "__main__":
    unittest.main()
