# 短线段方向标记 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将空海播放器的“方块＋大锥体”方向标记替换为短线段加小箭头尖端。

**Architecture:** 每个目标继续占用两个动态图层：一个 `Scatter3d` 方向线段和一个小型 `Cone` 箭头尖端。方向线段从目标当前显示位置出发；箭头尖端接在线段末端。保留 6 条动态图层和现有动画帧索引，避免影响播放、时间滑条或相机逻辑。

**Tech Stack:** Python 3.10、NumPy、Plotly 5.x、unittest。

## Global Constraints

- 只修改 `chapter3_trajectory_prototype/` 及本计划；不得修改 `V1 二维平面跨介质仿真/`。
- 不修改两份输入真值 CSV；导出后用 SHA-256 核验其内容未变。
- 不改动时间轴、播放／暂停、重绘、相机、水面、水体、轨迹或研究数据语义。
- 用户已确认：不显示方块；显示短彩色线段和小箭头尖端；无人机为橙色、无人船为绿色；悬停仍显示原有信息。
- 当前工作区为外部托管的 detached worktree；不提交、推送、重置或清理工作区。

---

### Task 1: 用行为测试锁定新的方向标记

**Files:**
- Modify: `chapter3_trajectory_prototype/tests/test_interactive_air_sea_player.py`

**Consumes:** `build_player_figure()` 返回的 Plotly figure 和现有小型内存轨迹夹具。

**Produces:** 能在实现错误地保留方块、把方向线过长、让箭头尖端脱离线段或丢失悬停信息时失败的测试。

- [x] **Step 1: 写入失败测试。**

```python
def test_direction_markers_are_short_lines_with_small_attached_heads(self):
    figure = self._figure()
    names = {trace.name for trace in figure.data}
    self.assertNotIn("无人机当前位置", names)
    self.assertNotIn("无人船当前位置", names)

    uav_shaft = next(trace for trace in figure.data if trace.name == "无人机速度方向线段")
    usv_shaft = next(trace for trace in figure.data if trace.name == "无人船航向/运动方向线段")
    uav_head = next(trace for trace in figure.data if trace.name == "无人机方向箭头尖端")
    usv_head = next(trace for trace in figure.data if trace.name == "无人船方向箭头尖端")

    self.assertEqual(uav_shaft.mode, "lines")
    self.assertEqual(usv_shaft.mode, "lines")
    self.assertIn("敌方无人机", uav_shaft.hovertemplate)
    self.assertIn("敌方无人船", usv_shaft.hovertemplate)
    self.assertLess(np.linalg.norm([uav_shaft.x[1] - uav_shaft.x[0], uav_shaft.y[1] - uav_shaft.y[0], uav_shaft.z[1] - uav_shaft.z[0]]), 16.1)
    self.assertLess(np.linalg.norm([uav_head.u[0], uav_head.v[0], uav_head.w[0]]), 4.1)
    self.assertEqual(uav_head.x[0], uav_shaft.x[1])
    self.assertEqual(uav_head.y[0], uav_shaft.y[1])
    self.assertEqual(uav_head.z[0], uav_shaft.z[1])
    self.assertEqual(usv_head.x[0], usv_shaft.x[1])
```

同时将“无人机样本结束后隐藏箭头”的现有测试扩展为：方向线段和箭头尖端均为不可见。

- [x] **Step 2: 运行目标测试，确认旧版的方块＋大锥体实现失败。**

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m unittest chapter3_trajectory_prototype.tests.test_interactive_air_sea_player.InteractiveAirSeaPlayerFigureTests.test_direction_markers_are_short_lines_with_small_attached_heads -v
```

预期：因缺少“无人机速度方向线段”等新图层而失败。

### Task 2: 最小化替换动态图层

**Files:**
- Modify: `chapter3_trajectory_prototype/create_interactive_air_sea_player.py`
- Modify: `chapter3_trajectory_prototype/README.md`
- Test: `chapter3_trajectory_prototype/tests/test_interactive_air_sea_player.py`

**Consumes:** Task 1 的新图层名称、长度和连接关系。

**Produces:** 无方块、短线段＋小箭头尖端的动态播放器。

- [x] **Step 1: 将可视总长度调整为 `30–45 m`，先沿真实方向前移总长的五分之一；用户随后要求提升尖端可见性，因此当前拆分为 `65%` 线段、`35%` 箭头尖端。**

```python
def _direction_marker_length(player_data: PlayerData) -> float:
    all_points = np.vstack((player_data.uav_display_xyz, player_data.usv_raw_xyz))
    horizontal_span = max(float(np.ptp(all_points[:, 0])), float(np.ptp(all_points[:, 1])), 1.0)
    return max(30.0, min(45.0, horizontal_span * 0.07))

def _split_direction_marker(vector: tuple[float, float, float]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    shaft = tuple(component * 0.75 for component in vector)
    head = tuple(component * 0.25 for component in vector)
    return shaft, head
```

- [x] **Step 2: 用两条 `Scatter3d(mode="lines")` 替换当前位置方块。**

每条方向线段先取 `marker_start = position + 0.20 * direction_vector`，再以 `marker_start` 和 `marker_start + shaft_vector` 作为两个端点；这段前置间隔避免方向线与已走轨迹重合。将既有 `_uav_hover_text()`／`_usv_hover_text()` 的结果赋给两个端点的 `text`，并使用：

```python
hovertemplate="%{text}<extra>敌方无人机</extra>"
```

无人船对应文字为 `敌方无人船`。两条线的 `visible` 条件与当前目标方向有效条件一致。

- [x] **Step 3: 将两个大 `Cone` 改为接在线段末端的小箭头尖端。**

每个 `Cone` 的 `x/y/z` 设为线段末端，`u/v/w` 设为 `head_vector`，保持 `anchor="tail"`、`sizemode="raw"`、现有颜色和 `showscale=False`。无人机结束后，线段和尖端一并隐藏。

- [x] **Step 4: 保持 `go.Frame(..., traces=[4,5,6,7,8,9])` 不变，并更新 README 的方向标记描述。**

README 要清楚说明：短线段表示方向，末端小尖端便于在三维空间中识别朝向；总长度不表示速度大小。

- [x] **Step 5: 运行 Task 1 的目标测试和完整播放器测试，确认通过。**

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m unittest chapter3_trajectory_prototype.tests.test_interactive_air_sea_player -v
```

### Task 3: 重新导出并做浏览器操作验证

**Files:**
- Regenerate: `chapter3_trajectory_prototype/output/20260731_130430/air_sea_trajectory_player.html`

**Consumes:** Task 2 的播放器和未改动的两份真值 CSV。

**Produces:** 可离线打开的最终 HTML 和真实浏览器操作证据。

- [x] **Step 1: 记录两份输入 CSV 的 SHA-256，再重新生成 HTML。**

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath 'chapter3_trajectory_prototype\output\20260731_130430\uav_representative_truth.csv','chapter3_trajectory_prototype\output\20260731_130430\usv_representative_truth.csv'
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' chapter3_trajectory_prototype\create_interactive_air_sea_player.py --uav-csv chapter3_trajectory_prototype\output\20260731_130430\uav_representative_truth.csv --usv-csv chapter3_trajectory_prototype\output\20260731_130430\usv_representative_truth.csv --output-html chapter3_trajectory_prototype\output\20260731_130430\air_sea_trajectory_player.html
```

- [x] **Step 2: 再次核验 CSV SHA-256 相同，并运行全套原型测试。**

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m unittest discover -s chapter3_trajectory_prototype\tests -v
```

- [ ] **Step 3: 用当前本地 HTML 做真实浏览器验证（当前被 Browser 对 `file://` 的安全策略阻止）。**

在页面中完成：刷新、点击播放、点击暂停、拖动时间滑条至中段、旋转／缩放三维视角、再次播放。记录是否观察到两条短线段、小箭头尖端、无方块、继续播放和相机行为；若浏览器机制无法自动化本地 `file://` 页面，则明确报告该限制，不将代码测试冒充人工验证。

## Plan Self-Review

- 设计中的所有已确认显示要求均由 Task 1–3 覆盖；没有改变数据、时间轴或跨章节接口。
- 动态 trace 数仍为 6，保证动画帧索引不变。
- 所有数值、图层名称、测试命令和文件路径已明确，无 TBD/TODO 占位符。
