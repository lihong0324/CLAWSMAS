"""Resolve separate Isaac and camera window regions without GUI dependencies."""

import argparse
from dataclasses import dataclass
import re
import subprocess
import sys


_MANUAL_HELP = (
    "Use an X11 session with two extended displays, or provide both "
    "--sim-geometry WIDTHxHEIGHT+X+Y and --camera-geometry WIDTHxHEIGHT+X+Y "
    "when automatic detection is unavailable. Window placement still requires X11 support."
)


@dataclass(frozen=True)
class WindowGeometry:
    width: int
    height: int
    x: int
    y: int

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Window width and height must be positive")

    @property
    def spec(self) -> str:
        return f"{self.width}x{self.height}{self.x:+d}{self.y:+d}"


@dataclass(frozen=True)
class Monitor:
    name: str
    geometry: WindowGeometry
    primary: bool = False


def parse_geometry(value: str) -> WindowGeometry:
    match = re.fullmatch(r"(\d+)x(\d+)([+-]\d+)([+-]\d+)", value)
    if match is None:
        raise ValueError("Expected WIDTHxHEIGHT+X+Y, for example 1920x1080+0+0")
    return WindowGeometry(*(int(part) for part in match.groups()))


def fit_aspect(region: WindowGeometry, width: int, height: int) -> WindowGeometry:
    """Largest width:height window inside region, centered, so the picture is never stretched."""
    scale = min(region.width / width, region.height / height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    return WindowGeometry(w, h, region.x + (region.width - w) // 2, region.y + (region.height - h) // 2)


def parse_xrandr_monitors(text: str) -> list[Monitor]:
    """Parse xrandr logical monitors, retaining their reported order and origins."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    header = re.fullmatch(r"Monitors:\s*(\d+)", lines[0]) if lines else None
    if header is None:
        raise ValueError("Unrecognized xrandr monitor output")
    monitors = []
    pattern = re.compile(
        r"\d+:\s+([+*]*)(\S+)\s+(\d+)(?:/\d+)?x(\d+)(?:/\d+)?"
        r"([+-]\d+)([+-]\d+)(?:\s+.*)?"
    )
    for line in lines[1:]:
        match = pattern.fullmatch(line)
        if match is None:
            raise ValueError(f"Invalid xrandr monitor row: {line}")
        flags, name, width, height, x, y = match.groups()
        monitors.append(Monitor(name, WindowGeometry(int(width), int(height), int(x), int(y)), "*" in flags))
    if len(monitors) != int(header[1]):
        raise ValueError("Incomplete xrandr monitor output")
    return monitors


def discover_windows_monitors() -> list[Monitor]:
    """Windows: enumerate monitors with the Win32 API, in physical pixels (DPI-aware)."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)   # per-monitor DPI aware: real pixel coordinates
    except (AttributeError, OSError):
        user32.SetProcessDPIAware()

    class MONITORINFOEXW(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT),
                    ("dwFlags", wintypes.DWORD), ("szDevice", wintypes.WCHAR * 32)]

    monitors = []
    proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC,
                                   ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)

    def callback(hmonitor, _hdc, _rect, _data):
        info = MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(MONITORINFOEXW)
        if user32.GetMonitorInfoW(hmonitor, ctypes.byref(info)):
            r = info.rcMonitor
            name = info.szDevice.replace("\\\\.\\", "")          # \\.\DISPLAY1 -> DISPLAY1
            monitors.append(Monitor(name, WindowGeometry(r.right - r.left, r.bottom - r.top, r.left, r.top),
                                    bool(info.dwFlags & 1)))      # MONITORINFOF_PRIMARY
        return True

    if not user32.EnumDisplayMonitors(None, None, proc_type(callback), 0):
        raise ValueError(f"Cannot discover monitors: EnumDisplayMonitors failed. {_MANUAL_HELP}")
    return monitors


def discover_monitors() -> list[Monitor]:
    """Read X11's active monitor layout; never silently guess when discovery fails."""
    if sys.platform == "win32":
        return discover_windows_monitors()
    try:
        result = subprocess.run(["xrandr", "--listmonitors"], capture_output=True,
                                text=True, timeout=3, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"Cannot discover monitors: {exc}. {_MANUAL_HELP}") from exc
    if result.returncode:
        reason = result.stderr.strip() or f"xrandr exited with status {result.returncode}"
        raise ValueError(f"Cannot discover monitors: {reason}. {_MANUAL_HELP}")
    try:
        return parse_xrandr_monitors(result.stdout)
    except ValueError as exc:
        raise ValueError(f"Cannot discover monitors: {exc}. {_MANUAL_HELP}") from exc


def validate_regions(sim: WindowGeometry, camera: WindowGeometry) -> tuple[WindowGeometry, WindowGeometry]:
    """Require separate regions; touching edges are valid, mirrored displays are not."""
    overlaps = (sim.x < camera.x + camera.width and camera.x < sim.x + sim.width
                and sim.y < camera.y + camera.height and camera.y < sim.y + sim.height)
    if overlaps:
        raise ValueError("Isaac and camera regions overlap. Select distinct extended displays "
                         "or provide nonoverlapping --sim-geometry and --camera-geometry regions.")
    return sim, camera


def select_layout(monitors: list[Monitor], sim_selector: str = "primary",
                  camera_selector: str = "secondary") -> tuple[WindowGeometry, WindowGeometry]:
    """Select by primary/secondary, one-based list index, or monitor connector name."""
    if len(monitors) < 2:
        raise ValueError(f"Dual-display mode needs at least two monitors; found {len(monitors)}. {_MANUAL_HELP}")
    primary = next((monitor for monitor in monitors if monitor.primary), monitors[0])
    secondary = next(monitor for monitor in monitors if monitor is not primary)

    def select(selector):
        if selector == "primary":
            return primary
        if selector == "secondary":
            return secondary
        if selector.isdigit() and 1 <= int(selector) <= len(monitors):
            return monitors[int(selector) - 1]
        for monitor in monitors:
            if monitor.name == selector:
                return monitor
        raise ValueError(f"Unknown monitor {selector!r}. Run --list and choose primary, secondary, "
                         "a one-based index, or a connector name.")

    sim, camera = select(sim_selector), select(camera_selector)
    return validate_regions(sim.geometry, camera.geometry)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List detected monitor names and geometries")
    parser.add_argument("--sim-monitor", default="primary", help="Isaac monitor: primary, secondary, index, or name")
    parser.add_argument("--camera-monitor", default="secondary", help="Camera monitor: primary, secondary, index, or name")
    parser.add_argument("--sim-geometry", type=parse_geometry)
    parser.add_argument("--camera-geometry", type=parse_geometry)
    args = parser.parse_args(argv)
    if (args.sim_geometry is None) != (args.camera_geometry is None):
        parser.error("Provide both --sim-geometry and --camera-geometry, or neither")
    try:
        if args.list:
            monitors = discover_monitors()
            for index, monitor in enumerate(monitors, 1):
                suffix = " primary" if monitor.primary else ""
                print(f"{index}: {monitor.name} {monitor.geometry.spec}{suffix}")
            return 0
        if args.sim_geometry is not None:
            sim, camera = validate_regions(args.sim_geometry, args.camera_geometry)
        else:
            sim, camera = select_layout(discover_monitors(), args.sim_monitor, args.camera_monitor)
    except ValueError as exc:
        parser.error(str(exc))
    print(sim.spec)
    print(camera.spec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
