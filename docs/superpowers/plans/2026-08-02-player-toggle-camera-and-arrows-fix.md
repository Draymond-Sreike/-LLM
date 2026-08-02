# Player Toggle, Camera, and Arrow Fix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the offline air-sea trajectory player use one play/pause toggle, preserve the user's 3D camera while animating, and visibly render both direction arrows.

**Architecture:** Keep Plotly's native `updatemenus` controls. Use one `animate` button with `args` for play and `args2` for pause. The 3D WebGL data traces (`Scatter3d` and `Cone`) require `redraw=True` while playing; otherwise the animation may advance internally while the visible scene remains still. Pause uses `redraw=False`. Direction vectors remain normalized by `_normalised_arrow`; the `go.Cone` traces use `sizemode="raw"` so that normalized map-unit vectors become visible map-unit arrows. Animation frames never set `layout.scene.camera`, and `scene.uirevision` preserves a manually adjusted camera as far as Plotly's 3D redraw allows.

**Tech Stack:** Python 3.10, Plotly 5.x, NumPy, `unittest`.

## Global Constraints

- Touch only the player script, player tests, README, and the regenerated HTML output under `chapter3_trajectory_prototype/`.
- Do not modify either input truth CSV or any file under `V1 二维平面跨介质仿真/`.
- Preserve `fromcurrent=True`, time-slider rewind behavior, the separate reset-camera button, and the display-only UAV offset.
- The worktree is dirty and detached; do not commit, push, reset, clean, or copy files to the E: drive checkout.

---

### Task 1: Lock the revised user-visible behavior with regression tests

**Files:**
- Modify: `chapter3_trajectory_prototype/tests/test_interactive_air_sea_player.py`

**Consumes:** `build_player_figure()` and the existing small in-memory trajectory fixture.

**Produces:** Tests proving there is one play/pause toggle, its play/pause arguments have the expected animation semantics, and both cones have a visible raw-size direction vector.

- [x] **Step 1: Write failing tests**

```python
def test_figure_uses_one_play_pause_toggle_with_webgl_redraw(self):
    figure = self._figure()
    menu = figure.layout.updatemenus[0]
    toggle = next(button for button in menu.buttons if button.label == "播放／暂停")
    self.assertTrue(menu.showactive)
    self.assertEqual(menu.active, -1)
    self.assertTrue(toggle.args[1]["fromcurrent"])
    self.assertTrue(toggle.args[1]["frame"]["redraw"])
    self.assertEqual(toggle.args2[0], [None])
    self.assertFalse(toggle.args2[1]["frame"]["redraw"])

def test_direction_cones_use_the_normalised_visible_map_length(self):
    figure = self._figure()
    uav_cone = next(trace for trace in figure.data if trace.name == "无人机速度方向")
    usv_cone = next(trace for trace in figure.data if trace.name == "无人船航向/运动方向")
    self.assertEqual(uav_cone.sizemode, "raw")
    self.assertEqual(usv_cone.sizemode, "raw")
    self.assertGreater(np.linalg.norm([uav_cone.u[0], uav_cone.v[0], uav_cone.w[0]]), 1.0)
    self.assertGreater(np.linalg.norm([usv_cone.u[0], usv_cone.v[0], usv_cone.w[0]]), 1.0)
```

- [x] **Step 2: Run the targeted test file and confirm the new assertions fail for the existing two-button/redraw/absolute-cone implementation.**

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m unittest chapter3_trajectory_prototype.tests.test_interactive_air_sea_player -v
```

### Task 2: Make the smallest player and documentation changes

**Files:**
- Modify: `chapter3_trajectory_prototype/create_interactive_air_sea_player.py`
- Modify: `chapter3_trajectory_prototype/README.md`

**Consumes:** Task 1's test contract.

**Produces:** One native Plotly `播放／暂停` toggle with `args2`, redraw-enabled 3D playback, raw-sized cone arrows, and updated usage notes.

- [x] **Step 1: Replace the play and pause controls with one native toggle.**

```python
{
    "label": "播放／暂停",
    "method": "animate",
    "args": [None, _animation_options(100, from_current=True)],
                        "args2": [[None], _animation_options(0, redraw=False)],
}
```

Set the containing menu's `showactive` to `True` and `active` to `-1`, so the first click invokes the play branch rather than the pause branch; leave `恢复默认视角` as its own `relayout` button.

- [x] **Step 2: Change `_animation_options()` so playback uses `{"duration": frame_duration_ms, "redraw": True}`; keep the pause branch explicitly at `redraw=False`.**

This correction was necessary after user validation showed that `redraw=False` prevents the 3D WebGL scene from visibly advancing. No frame may update `layout.scene.camera`; `scene.uirevision` remains unchanged.

- [x] **Step 3: Change both `go.Cone` traces to `sizemode="raw"` and remove the undersized `sizeref=0.35`.**

The existing normalized `u/v/w` vector already provides a fixed visual arrow length in metres.

- [x] **Step 4: Change the README control description to say one `播放／暂停` toggle and explain that it resumes from the current frame without resetting the manually adjusted viewing angle.**

### Task 3: Regenerate and verify the deliverable

**Files:**
- Regenerate: `chapter3_trajectory_prototype/output/20260731_130430/air_sea_trajectory_player.html`

**Consumes:** Task 2 implementation and the existing truth CSV files.

**Produces:** The local HTML file reflects the new controls and arrows without modifying input CSVs.

- [x] **Step 1: Run the targeted player test file; then run the full trajectory-prototype test suite.**

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m unittest chapter3_trajectory_prototype.tests.test_interactive_air_sea_player -v
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m unittest discover -s chapter3_trajectory_prototype\tests -v
```

- [x] **Step 2: Regenerate the HTML from the unchanged CSV inputs.**

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' chapter3_trajectory_prototype\create_interactive_air_sea_player.py `
  --uav-csv chapter3_trajectory_prototype\output\20260731_130430\uav_representative_truth.csv `
  --usv-csv chapter3_trajectory_prototype\output\20260731_130430\usv_representative_truth.csv `
  --output-html chapter3_trajectory_prototype\output\20260731_130430\air_sea_trajectory_player.html
```

- [x] **Step 3: Verify the output HTML contains the native toggle configuration and raw cone sizing, and report the one remaining manual check: refresh the open local page, move the camera, play/pause, and confirm both arrows are visible.**
