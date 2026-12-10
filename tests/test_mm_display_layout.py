"""Display selection tests requiring only Python's standard library."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError
import io
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "python" / "mm_gripper" / "display_layout.py"
sys.path.insert(0, str(SCRIPT.parent))
import display_layout as layout

# These tests exercise the xrandr path; on Windows discover_monitors() would use the Win32 API instead.
_linux_platform = patch.object(layout.sys, "platform", "linux")


def setUpModule():
    _linux_platform.start()


def tearDownModule():
    _linux_platform.stop()


XRANDR = """Monitors: 3
 0: +HDMI-0 1920/527x1080/296-1920+180 HDMI-0
 1: +*DP-2 2560/597x1440/336+0+0 DP-2
 2: +DP-3 1920/527x1080/296+2560-1080 DP-3
"""


class GeometryTests(unittest.TestCase):
    def test_signed_offsets_round_trip_without_reinterpreting_negative_origin(self):
        geometry = layout.parse_geometry("1920x1080-1920-200")
        self.assertEqual((geometry.width, geometry.height, geometry.x, geometry.y),
                         (1920, 1080, -1920, -200))
        self.assertEqual(geometry.spec, "1920x1080-1920-200")
        with self.assertRaises(FrozenInstanceError):
            geometry.x = 0

    def test_malformed_or_nonpositive_geometry_is_rejected(self):
        for value in ("1920x1080", "1920x1080+0", "1920x1080+0+0junk", "0x1080+0+0",
                      "1920x0+0+0", "-1920x1080+0+0", "1920.5x1080+0+0", ""):
            with self.subTest(value=value), self.assertRaises(ValueError):
                layout.parse_geometry(value)

    def test_direct_geometry_construction_rejects_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            layout.WindowGeometry(0, 1080, 0, 0)


class MonitorTests(unittest.TestCase):
    def test_xrandr_preserves_connector_order_primary_and_signed_geometry(self):
        monitors = layout.parse_xrandr_monitors(XRANDR)
        self.assertEqual([(m.name, m.geometry.spec, m.primary) for m in monitors], [
            ("HDMI-0", "1920x1080-1920+180", False),
            ("DP-2", "2560x1440+0+0", True),
            ("DP-3", "1920x1080+2560-1080", False),
        ])

    def test_default_uses_flagged_primary_then_first_distinct_monitor(self):
        sim, camera = layout.select_layout(layout.parse_xrandr_monitors(XRANDR))
        self.assertEqual((sim.spec, camera.spec),
                         ("2560x1440+0+0", "1920x1080-1920+180"))

    def test_missing_primary_falls_back_to_first_then_second(self):
        monitors = layout.parse_xrandr_monitors(XRANDR.replace("+*DP-2", "+DP-2"))
        sim, camera = layout.select_layout(monitors)
        self.assertEqual((sim.spec, camera.spec),
                         ("1920x1080-1920+180", "2560x1440+0+0"))

    def test_connector_and_one_based_index_selectors(self):
        monitors = layout.parse_xrandr_monitors(XRANDR)
        sim, camera = layout.select_layout(monitors, "3", "DP-2")
        self.assertEqual((sim.spec, camera.spec),
                         ("1920x1080+2560-1080", "2560x1440+0+0"))

    def test_invalid_selector_or_same_monitor_is_rejected(self):
        monitors = layout.parse_xrandr_monitors(XRANDR)
        for sim, camera in (("0", "secondary"), ("4", "secondary"),
                            ("unknown", "secondary"), ("primary", "2")):
            with self.subTest(sim=sim, camera=camera), self.assertRaises(ValueError):
                layout.select_layout(monitors, sim, camera)

    def test_fewer_than_two_monitors_is_rejected(self):
        for monitors in ([], layout.parse_xrandr_monitors(XRANDR)[:1]):
            with self.subTest(count=len(monitors)), self.assertRaises(ValueError):
                layout.select_layout(monitors)

    def test_overlapping_or_mirrored_regions_are_rejected(self):
        sim = layout.parse_geometry("1920x1080+0+0")
        for spec in ("1920x1080+0+0", "1920x1080+1919+0", "800x600-799-599"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                layout.validate_regions(sim, layout.parse_geometry(spec))

    def test_touching_edges_are_valid_horizontally_and_vertically(self):
        sim = layout.parse_geometry("1920x1080+0+0")
        for spec in ("1920x1080+1920+0", "1920x1080+0-1080"):
            camera = layout.parse_geometry(spec)
            self.assertEqual(layout.validate_regions(sim, camera), (sim, camera))

    def test_malformed_xrandr_rows_or_incomplete_count_fail_closed(self):
        for output in ("not monitor output", "Monitors: 1\n broken row\n",
                       "Monitors: 2\n 0: +DP-1 1920/500x1080/300+0+0 DP-1\n"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                layout.parse_xrandr_monitors(output)


class DiscoveryTests(unittest.TestCase):
    def test_discovery_returns_parsed_monitors(self):
        completed = subprocess.CompletedProcess(["xrandr", "--listmonitors"], 0, XRANDR, "")
        with patch.object(layout.subprocess, "run", return_value=completed):
            self.assertEqual([m.name for m in layout.discover_monitors()], ["HDMI-0", "DP-2", "DP-3"])

    def test_unavailable_xrandr_and_timeout_explain_manual_geometry_option(self):
        for error in (FileNotFoundError("xrandr"), subprocess.TimeoutExpired("xrandr", 3)):
            with self.subTest(error=error), patch.object(layout.subprocess, "run", side_effect=error):
                with self.assertRaisesRegex(ValueError, "--sim-geometry.*--camera-geometry"):
                    layout.discover_monitors()

    def test_failed_xrandr_display_and_invalid_output_are_actionable(self):
        for completed in (
            subprocess.CompletedProcess(["xrandr"], 1, "", "Can't open display"),
            subprocess.CompletedProcess(["xrandr"], 0, "invalid", ""),
        ):
            with self.subTest(result=completed), patch.object(layout.subprocess, "run", return_value=completed):
                with self.assertRaisesRegex(ValueError, "--sim-geometry.*--camera-geometry"):
                    layout.discover_monitors()


class DisplayCliTests(unittest.TestCase):
    def test_manual_regions_emit_exactly_two_specs_without_discovery(self):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--sim-geometry", "1920x1080+0+0",
             "--camera-geometry", "2560x1440-2560-200"],
            capture_output=True, text=True, timeout=5,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "1920x1080+0+0\n2560x1440-2560-200\n")
        self.assertEqual(result.stderr, "")

    def test_partial_manual_geometry_fails_instead_of_guessing(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            layout.main(["--sim-geometry", "1920x1080+0+0"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--camera-geometry", stderr.getvalue())

    def test_manual_overlapping_regions_fail_with_no_geometry_on_stdout(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            layout.main(["--sim-geometry", "1920x1080+0+0", "--camera-geometry", "1920x1080+0+0"])
        self.assertEqual(raised.exception.code, 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("overlap", stderr.getvalue().lower())

    def test_default_cli_emits_only_primary_and_secondary_specs(self):
        completed = subprocess.CompletedProcess(["xrandr"], 0, XRANDR, "")
        stdout = io.StringIO()
        with patch.object(layout.subprocess, "run", return_value=completed), redirect_stdout(stdout):
            self.assertEqual(layout.main([]), 0)
        self.assertEqual(stdout.getvalue(), "2560x1440+0+0\n1920x1080-1920+180\n")

    def test_list_includes_selector_indices_names_and_geometries(self):
        completed = subprocess.CompletedProcess(["xrandr"], 0, XRANDR, "")
        stdout = io.StringIO()
        with patch.object(layout.subprocess, "run", return_value=completed), redirect_stdout(stdout):
            self.assertEqual(layout.main(["--list"]), 0)
        lines = stdout.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertRegex(lines[0], r"1\b.*HDMI-0.*1920x1080-1920\+180")
        self.assertIn("primary", lines[1])


if __name__ == "__main__":
    unittest.main()


class FitAspectTests(unittest.TestCase):
    def test_fit_keeps_ratio_and_centers_inside_region(self):
        cases = ((layout.WindowGeometry(1024, 1464, 1536, 0), (1024, 576, 1536, 444)),   # 直的區域：上下置中
                 (layout.WindowGeometry(2560, 1080, 0, 0), (1920, 1080, 320, 0)),       # 太寬：左右置中
                 (layout.WindowGeometry(1920, 1080, 1920, 0), (1920, 1080, 1920, 0)))   # 剛好 16:9
        for region, expected in cases:
            with self.subTest(region=region):
                g = layout.fit_aspect(region, 1920, 1080)
                self.assertEqual((g.width, g.height, g.x, g.y), expected)
