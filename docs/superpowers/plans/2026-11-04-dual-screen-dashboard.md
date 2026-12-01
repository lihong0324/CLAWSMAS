# Dual-screen dashboard implementation plan

**Goal:** Integrate the two screens in the user's supplied `手勢控制夾爪遊戲UI.zip`, latest design `#t3 / #3a`, into the live gripper game.

**Architecture:** Preserve the two Python processes. Screen 1 uses an omni.ui frame around a real Isaac viewport; screen 2 uses OpenCV/Pillow with live camera and existing gesture controls. No browser bridge or new runtime dependency. Both reuse the existing monitor placement launcher.

**Reference:** `Gripper Game UI.dc.html` from the user archive (read through `/home/sean/SeanPC_Share`). The selected 1920×1080 design has an 88px header, off-white #f3f2f2, black #201e1d rules, red #ec3013 accents. Screen 1 has a 112px footer; screen 2 a 600px sidebar.

**Constraints:** Keep inference/input coordinates intact; fit both camera and simulator without cropping. Use real score, state, FPS, hand detection and measured grip. The existing game respawns scored objects, so use cumulative counts and actual basket/object labels instead of the mock's fixed 120 points and 1/2 completion. Preserve classic HUD and all controls.

## Tasks

- [x] Screen 2: `dashboard_hud.py`, same draw/hit contract as Hud; inverse `camera_point(x,y)` for mouse simulation; play/pro panels; state and coordinate tests; PNG preview.
- [x] Screen 1: `isaac_dashboard.py`, `IsaacDashboard(shared_globals).update()/close()`, real viewport and live chrome; offline layout/state tests. No physics edits.
- [x] Integration: `--ui dashboard|classic`, dashboard mouse routing, shortcut click handling, camera-independent status refresh; `--dashboard` Isaac flag; dual-screen wrapper selects the new UI.
- [x] Verification: full offline pytest, controller smoke for keyboard/buttons and stale camera, syntax checks, separate review. Actual Isaac/GPU and physical monitor checks remain unavailable in this runtime.
- [x] Document launch, classic fallback, source reference and practical verification limits.

Implementation review found no blocking defects. A 64-frame real OpenCV/Xvfb run exercised fullscreen, play/pro, pause, home, restart, open and quit. The controller outage test renders the real dashboard and clicks its real pause/mode hit regions with camera and native window boundaries stubbed. Isaac checks cover pure layout and measured-state calculations plus documented API review, not runtime rendering. Previews in `docs/ui/` use synthetic hands and sample data.

## Review focus

- Camera freeze or no first frame must not leave an old connected/tracking status visible.
- Camera letterboxing and sidebar clicks must not move synthetic hands; release outside video must clear a held mouse button.
- Both screen 1 render path and game-camera transform must remain live after editor UI is hidden.
- Resize and play/pro transitions must keep all controls reachable.
- Unknown or invalid measurement must display unknown rather than a fabricated grip percentage.
