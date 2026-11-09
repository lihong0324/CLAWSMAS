"""Native screen-1 presentation around the live Isaac camera.

Only ``IsaacDashboard`` imports Kit. The state/layout helpers are usable offline.
The launcher must not use Kit's global hide-UI mode for this presentation. Call
update() after each simulation step, and close() before SimulationApp.close().

API references:
https://docs.omniverse.nvidia.com/kit/docs/omni.kit.widget.viewport/latest/omni.kit.widget.viewport/omni.kit.widget.viewport.ViewportWidget.html
https://docs.omniverse.nvidia.com/kit/docs/omni.kit.viewport.docs/latest/viewport_api.html
https://docs.omniverse.nvidia.com/kit/docs/omni.ui/latest/omni.ui/omni.ui.Window.html
"""

from dataclasses import dataclass
import math
import time


PAPER = 0xFFF2F2F3                 # omni.ui packs colors as ABGR
INK = 0xFF1D1E20
RED = 0xFF1330EC
RED_TEXT = 0xFF0018AE
MUTED = 0xFF414144
OBJECT_NAMES = {"cube": "方塊", "cylinder": "圓柱", "bar": "長條"}


@dataclass(frozen=True)
class ObjectChip:
    name: str
    color: tuple


@dataclass(frozen=True)
class DashboardState:
    score: int
    objects: tuple
    openness_percent: int | None
    mode_text: str

    @property
    def placed_text(self):
        # Every successful placement respawns an object; there is no finite total.
        return f"累計放入 {self.score} 件"

    @property
    def gripper_text(self):
        if self.openness_percent is None:
            return "待測量"
        if self.openness_percent >= 80:
            return "張開"
        if self.openness_percent <= 20:
            return "合攏"
        return "半開"

    @property
    def active_segments(self):
        return 0 if self.openness_percent is None else int(self.openness_percent / 10 + .5)


def gripper_openness(measured):
    """Invert measured root-joint curl, never the requested gesture command.

All three joints must be available: missing/invalid telemetry must not look like
a physically open gripper. Overclose is valid controller output, capped at 100%.
"""
    try:
        values = [float(measured[jaw]) for jaw in ("A", "B", "C")]
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in values):
        return None
    return 1.0 - sum(max(0.0, min(1.0, value)) for value in values) / 3.0


def dashboard_state(shared_globals, measured):
    state = shared_globals.get("my", {})
    game = state.get("game", {})
    openness = gripper_openness(measured)
    gifts = state.get("gifts") or {}             # 掃碼換禮物：物體名稱 -> 換上的禮物名稱（外觀換了，物理不變）
    objects = tuple(ObjectChip(OBJECT_NAMES.get(obj["name"], obj["name"])
                               + (f" → {gifts[obj['name']]}" if gifts.get(obj["name"]) else ""), tuple(obj["color"]))
                    for obj in shared_globals.get("MY_OBJECTS", ()))
    return DashboardState(
        score=int(game.get("score", 0)), objects=objects,
        openness_percent=None if openness is None else int(openness * 100 + .5),
        mode_text="已暫停" if state.get("cmd", {}).get("paused") else "遊玩模式",
    )


@dataclass(frozen=True)
class DashboardLayout:
    width: float
    height: float
    scale: float
    line: float
    header_height: float
    footer_height: float
    scene_height: float
    viewport_width: float
    viewport_height: float
    side_padding: float
    vertical_padding: float


def dashboard_layout(width, height):
    """Fit a complete 16:9 camera image between the reference's two chrome rows."""
    width, height = max(1.0, float(width)), max(1.0, float(height))
    scale = min(width / 1920, height / 1080)
    line = min(2.0, height / 540)
    header, footer = height * 88 / 1080, height * 112 / 1080
    scene = height - header - footer - 2 * line
    viewport_width = min(width, scene * 16 / 9)
    viewport_height = viewport_width * 9 / 16
    return DashboardLayout(width, height, scale, line, header, footer, scene,
                           viewport_width, viewport_height,
                           (width - viewport_width) / 2, (scene - viewport_height) / 2)


def _ui_color(rgb):
    r, g, b = (int(max(0.0, min(1.0, float(value))) * 255 + .5) for value in rgb)
    return 0xFF000000 | b << 16 | g << 8 | r


class IsaacDashboard:
    """Read-only presentation of controller state, with its own live viewport."""

    def __init__(self, shared_globals):
        import carb.settings
        import omni.appwindow
        import omni.kit.mainwindow
        import omni.ui as ui
        from omni.kit.widget.viewport import ViewportWidget

        self._ui = ui
        self._shared = shared_globals
        self._app_window = omni.appwindow.get_default_app_window()
        self._window = None
        self._viewport = None
        self._suspended_viewports = []
        self._editor_windows = []
        self._editor_chrome = []
        self._settings = carb.settings.get_settings()
        self._previous_hide_ui = self._settings.get_as_bool("/app/window/hideUi")
        self._labels = {}
        self._segments = []
        self._last_update = 0.0
        self._size = None
        self._state = dashboard_state(shared_globals, {})
        self._closed = False
        try:
            # Visibility alone does not guarantee existing render products stop
            # consuming GPU time. Preserve their flags before hiding the editor.
            for widget in ViewportWidget.get_instances():
                if widget.usd_context_name == "":
                    api = widget.viewport_api
                    self._suspended_viewports.append((api, api.updates_enabled))
                    api.updates_enabled = False

            # Kit's F7 / hideUi setting suppresses *all* omni.ui windows, including
            # a dashboard created afterward. Keep UI rendering enabled and hide
            # each pre-existing editor window instead of using that global switch.
            self._settings.set("/app/window/hideUi", False)
            for window in ui.Workspace.get_windows():
                if window.title != "DockSpace":
                    self._editor_windows.append((window, window.visible))
                    window.visible = False
            main_window = omni.kit.mainwindow.get_main_window()
            if main_window is not None:
                for widget in (main_window.get_main_menu_bar(), main_window.get_status_bar_frame()):
                    self._editor_chrome.append((widget, widget.visible))
                    widget.visible = False

            flags = (ui.WINDOW_FLAGS_NO_TITLE_BAR | ui.WINDOW_FLAGS_NO_RESIZE
                     | ui.WINDOW_FLAGS_NO_MOVE | ui.WINDOW_FLAGS_NO_COLLAPSE
                     | ui.WINDOW_FLAGS_NO_SCROLLBAR | ui.WINDOW_FLAGS_NO_SCROLL_WITH_MOUSE
                     | ui.WINDOW_FLAGS_NO_SAVED_SETTINGS | ui.WINDOW_FLAGS_NO_DOCKING)
            self._window = ui.Window(
                "MM Gripper · Screen 1", width=1920, height=1080,
                position_x=0, position_y=0, padding_x=0, padding_y=0,
                flags=flags, noTabBar=True, raster_policy=ui.RasterPolicy.NEVER,
            )
            self._window.frame.set_style({
                "Window": {"background_color": PAPER, "border_width": 0, "border_radius": 0},
                "Label": {"color": INK},
            })
            self._layout = dashboard_layout(1920, 1080)
            with self._window.frame:
                with ui.ZStack():
                    ui.Rectangle(style={"background_color": PAPER})
                    with ui.VStack(spacing=0):
                        self._header = ui.Frame(height=self._layout.header_height)
                        self._header.set_build_fn(self._build_header)
                        self._top_rule = ui.Rectangle(height=2, style={"background_color": INK})
                        with ui.ZStack():
                            ui.Rectangle(style={"background_color": PAPER})
                            with ui.VStack(spacing=0):
                                self._top_pad = ui.Spacer(height=0)
                                with ui.HStack(spacing=0):
                                    self._left_pad = ui.Spacer(width=0)
                                    self._viewport_frame = ui.Frame()
                                    with self._viewport_frame:
                                        self._viewport = ViewportWidget(
                                            usd_context_name="",
                                            camera_path=shared_globals.get("MY_GAME_CAMERA_PATH", "/World/game"),
                                            resolution=(1280, 720),
                                        )
                                        self._viewport.fill_frame = False
                                        self._viewport.expand_viewport = False
                                    self._right_pad = ui.Spacer(width=0)
                                self._bottom_pad = ui.Spacer(height=0)
                        self._bottom_rule = ui.Rectangle(height=2, style={"background_color": INK})
                        self._footer = ui.Frame(height=self._layout.footer_height)
                        self._footer.set_build_fn(self._build_footer)
            self.update()
        except Exception:
            self.close()
            raise

    def _label(self, text, size, color=INK, **kwargs):
        return self._ui.Label(text, style={"font_size": size * self._layout.scale, "color": color},
                              **kwargs)

    def _rule(self):
        self._ui.Rectangle(width=self._layout.line, style={"background_color": INK})

    def _build_header(self):
        ui, s = self._ui, self._layout.scale
        with ui.HStack(spacing=0):
            with ui.HStack(width=244 * s, spacing=16 * s):
                ui.Spacer(width=16 * s)
                with ui.VStack(width=20 * s):
                    ui.Spacer()
                    ui.Rectangle(height=20 * s, style={"background_color": RED})
                    ui.Spacer()
                self._label("夾爪手勢", 28)
            self._rule()
            with ui.HStack(width=264 * s, spacing=12 * s):
                ui.Spacer(width=20 * s)
                with ui.VStack(width=82 * s):
                    ui.Spacer()
                    with ui.ZStack(height=32 * s):
                        ui.Rectangle(style={"background_color": INK})
                        self._label("螢幕 1", 20, PAPER, alignment=ui.Alignment.CENTER)
                    ui.Spacer()
                self._labels["mode"] = self._label(self._state.mode_text, 20)
            self._rule()
            with ui.HStack(width=192 * s):
                ui.Spacer(width=32 * s)
                self._label("Isaac Sim", 20)
            self._rule()
            ui.Spacer()
            with ui.ZStack(width=264 * s):
                ui.Rectangle(style={"background_color": INK})
                with ui.HStack(spacing=20 * s):
                    ui.Spacer(width=20 * s)
                    self._label("分數", 20, PAPER, width=48 * s)
                    self._labels["score"] = self._label(str(self._state.score), 56, PAPER)
                    ui.Spacer(width=20 * s)

    def _build_footer(self):
        ui, s = self._ui, self._layout.scale
        self._segments = []
        with ui.HStack(spacing=0):
            with ui.HStack(width=ui.Fraction(1.1), spacing=0):
                ui.Spacer(width=32 * s)
                with ui.VStack(spacing=4 * s):
                    ui.Spacer()
                    self._label("任務目標", 16, RED_TEXT, height=24 * s)
                    self._label("把物體放進籃子", 28, height=40 * s)
                    ui.Spacer()
                ui.Spacer(width=32 * s)
            self._rule()
            with ui.HStack(width=ui.Fraction(1), spacing=0):
                ui.Spacer(width=32 * s)
                with ui.VStack(spacing=8 * s):
                    ui.Spacer()
                    self._labels["placed"] = self._label(self._state.placed_text, 16, RED_TEXT,
                                                          height=24 * s)
                    with ui.HStack(height=32 * s, spacing=24 * s):
                        for obj in self._state.objects:
                            with ui.HStack(spacing=12 * s):
                                with ui.VStack(width=22 * s):
                                    ui.Spacer()
                                    ui.Rectangle(height=22 * s, style={"background_color": _ui_color(obj.color),
                                                                 "border_color": INK, "border_width": 2 * s})
                                    ui.Spacer()
                                self._label(obj.name, 24)
                    ui.Spacer()
                ui.Spacer(width=32 * s)
            self._rule()
            with ui.HStack(width=ui.Fraction(.9), spacing=0):
                ui.Spacer(width=32 * s)
                with ui.VStack(spacing=8 * s):
                    ui.Spacer()
                    with ui.HStack(height=24 * s):
                        self._label("夾爪", 16, RED_TEXT)
                        self._labels["percent"] = self._label(self._percent_text(), 20, MUTED,
                                                              alignment=ui.Alignment.RIGHT_CENTER)
                    with ui.HStack(height=40 * s, spacing=16 * s):
                        self._labels["gripper"] = self._label(self._state.gripper_text, 32, width=100 * s)
                        with ui.VStack():
                            ui.Spacer()
                            with ui.HStack(height=24 * s, spacing=4 * s):
                                for index in range(10):
                                    self._segments.append(ui.Rectangle(style=self._segment_style(index)))
                            ui.Spacer()
                    ui.Spacer()
                ui.Spacer(width=32 * s)

    def _segment_style(self, index):
        return {"background_color": RED if index < self._state.active_segments else PAPER,
                "border_color": INK, "border_width": 2 * self._layout.scale}

    def _percent_text(self):
        value = self._state.openness_percent
        return "張開程度 —" if value is None else f"張開程度 {value}%"

    def _resize(self):
        # omni.ui lengths use logical pixels, while the render texture uses pixels.
        dpi = max(.1, self._app_window.get_ui_scale())
        width = max(1, self._app_window.get_width()) / dpi
        height = max(1, self._app_window.get_height()) / dpi
        size = (width, height, dpi)
        if size == self._size:
            return
        self._size = size
        layout = self._layout = dashboard_layout(width, height)
        self._window.width, self._window.height = width, height
        self._window.position_x = self._window.position_y = 0
        # Unlike Window geometry and constructor kwargs, Widget setters require
        # Length objects in Kit (plain floats raise TypeError on the first resize).
        pixel = self._ui.Pixel
        self._header.height = pixel(layout.header_height)
        self._footer.height = pixel(layout.footer_height)
        self._top_rule.height = self._bottom_rule.height = pixel(layout.line)
        self._top_pad.height = self._bottom_pad.height = pixel(layout.vertical_padding)
        self._left_pad.width = self._right_pad.width = pixel(layout.side_padding)
        self._viewport_frame.width = pixel(layout.viewport_width)
        self._viewport_frame.height = pixel(layout.viewport_height)
        # Keep the render itself 16:9, rather than allowing the narrow chrome-free
        # band to change the camera projection or crop the gripper.
        unit = max(1, int(min(layout.viewport_width * dpi / 16, layout.viewport_height * dpi / 9)))
        self._viewport.viewport_api.resolution = (unit * 16, unit * 9)
        self._header.rebuild()
        self._footer.rebuild()

    def update(self):
        """Refresh labels at 10 Hz; the viewport renders independently every frame."""
        now = time.monotonic()
        if self._closed or now - self._last_update < .1:
            return
        self._last_update = now
        measured = {}
        reader = self._shared.get("_my_measured_gripper")
        if reader is not None:
            try:
                measured = reader()
            except (RuntimeError, ValueError):
                # Physics can temporarily lack joint state during stop/restart.
                pass
        old_objects = self._state.objects
        self._state = dashboard_state(self._shared, measured)
        self._resize()
        if old_objects != self._state.objects:
            self._footer.rebuild()
        values = {"mode": self._state.mode_text, "score": str(self._state.score),
                  "placed": self._state.placed_text, "percent": self._percent_text(),
                  "gripper": self._state.gripper_text}
        for key, label in self._labels.items():
            if label.text != values[key]:
                label.text = values[key]
        for index, segment in enumerate(self._segments):
            segment.style = self._segment_style(index)

    def close(self):
        """Release the render product and restore the suspended editor viewports."""
        if self._closed:
            return
        self._closed = True
        if self._viewport is not None:
            self._viewport.destroy()
            self._viewport = None
        if self._window is not None:
            self._window.visible = False
            self._window.destroy()
            self._window = None
        for api, enabled in self._suspended_viewports:
            try:
                api.updates_enabled = enabled
            except (ReferenceError, RuntimeError):
                pass  # The original editor viewport may already have been closed.
        self._suspended_viewports.clear()
        for window, visible in self._editor_windows + self._editor_chrome:
            try:
                window.visible = visible
            except (ReferenceError, RuntimeError):
                pass
        self._editor_windows.clear()
        self._editor_chrome.clear()
        self._settings.set("/app/window/hideUi", self._previous_hide_ui)
        self._labels.clear()
        self._segments.clear()
