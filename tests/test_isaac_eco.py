import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import isaac_eco  # noqa: E402


class FakeSettings:
    def __init__(self):
        self.values = {}

    def set(self, path, value):
        self.values[path] = value


class FakeViewport:
    resolution_scale = 1.0


class ClosedViewport:
    @property
    def resolution_scale(self):
        return 1.0

    @resolution_scale.setter
    def resolution_scale(self, value):
        raise RuntimeError("viewport closed")


def test_eco_requested_by_flag_or_env():
    assert isaac_eco.eco_requested(["launch.py", "--eco"], {})
    assert isaac_eco.eco_requested(["launch.py"], {"MM_ECO": "1"})
    assert isaac_eco.eco_requested(["launch.py"], {"MM_ECO": " On "})
    assert not isaac_eco.eco_requested(["launch.py"], {"MM_ECO": "0"})
    assert not isaac_eco.eco_requested(["launch.py"], {})


def test_apply_eco_render_sets_rtx_and_scales_live_viewports():
    settings = FakeSettings()
    live = FakeViewport()
    count = isaac_eco.apply_eco_render(settings, [live, ClosedViewport()])
    assert count == 1
    assert live.resolution_scale == isaac_eco.ECO_RESOLUTION_SCALE
    assert settings.values == isaac_eco.ECO_RTX_SETTINGS
    assert settings.values["/rtx/reflections/enabled"] is False


def test_eco_is_cheaper_than_default_fps():
    assert 0 < isaac_eco.ECO_MAX_FPS < 30
    assert 0 < isaac_eco.ECO_RESOLUTION_SCALE < 1
