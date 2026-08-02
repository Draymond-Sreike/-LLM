# 统一空海轨迹交互播放器实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**目标：** 为当前无人机和无人船代表性真值 CSV 生成一个单文件、离线可打开的 Plotly 三维交互播放器，用于人工检查轨迹外观与运动方向。

**架构：** 新脚本只读两份真值 CSV，把它们转换为统一的播放时间轴和显示层数据；无人机仅在显示层沿 `y` 轴平移 `-250 m`。Plotly 图由静态环境（空海分界、水体、完整参考轨迹）和逐帧更新的动态对象（已走轨迹、当前位置、方向箭头）组成，最后把 Plotly 前端库和数据内嵌到一个 HTML 文件中。

**技术栈：** Python 3.10、标准库 `csv`/`argparse`/`dataclasses`、NumPy、Plotly 5.x、`unittest`。

## 全局约束

- 仅新增 `chapter3_trajectory_prototype/create_interactive_air_sea_player.py`、其单元测试及 README 说明；不得修改 `V1 二维平面跨介质仿真/`、既有真值 CSV、PNG、JSON 或滤波代码。
- 输入固定采用当前真值层字段：无人机需要 `time_s,x_m,y_m,z_m,speed_mps,chi_rad,gamma_rad,vx_mps,vy_mps,vz_mps`；无人船需要 `time_s,x_m,y_m,speed_mps,psi_rad,vx_mps,vy_mps`。
- 原始世界／地图坐标不得改变；无人机 `(0,-250,0) m` 的偏移只发生在播放器显示数据中，无人船不偏移。
- 当前样本的公共播放时间轴应为 `0–48 s`、步长 `0.1 s`；无人机在 `41 s` 后保持终点标记并隐藏方向箭头，不能伪造继续运动。
- `z=0` 是半透明水面／空气分界；水面下是浅蓝色半透明水体，不显示“水下”文字。
- 箭头表示速度／航迹方向，不表示无人机机体姿态；无人船在零侧滑、正向航行假设下可同时解释为航向和运动方向。箭头长度是固定的视觉长度，悬浮信息显示真实速度。
- 输出 HTML 必须以 `include_plotlyjs=True`、`full_html=True` 写出；双击本地文件即可查看，不读取外部 CSV、不启动 Web 服务、不引入 Dash/Three.js/Node.js。
- 播放器只是预实验展示层，不能被表述为滤波结果、未来预测、真实联合追逃场景或论文正式评价图。
- 当前工作树有用户已有改动且为 detached HEAD；本任务不执行 `git reset`、`git clean`、提交、推送或复制到 E 盘主检出。

---

## 文件结构与职责

| 路径 | 职责 |
|---|---|
| `chapter3_trajectory_prototype/create_interactive_air_sea_player.py` | CSV 校验、显示层数据组织、Plotly 三维图与动画帧构建、离线 HTML 导出、命令行入口。 |
| `chapter3_trajectory_prototype/tests/test_interactive_air_sea_player.py` | 以小型内存轨迹和临时 CSV 验证数据接口、时间对齐、平移、结束隐藏、相机保留和 HTML 导出。 |
| `chapter3_trajectory_prototype/README.md` | 记录依赖安装、生成命令、输出位置、浏览器使用方法和展示层边界。 |
| `chapter3_trajectory_prototype/output/20260731_130430/air_sea_trajectory_player.html` | 本轮针对当前代表性真值数据生成的交付物；仅新增，不覆盖现有输出。 |

## 公共接口

```python
@dataclass(frozen=True)
class PlayerData:
    timeline_s: np.ndarray
    uav_raw_xyz: np.ndarray        # shape: (n_uav, 3)
    uav_display_xyz: np.ndarray    # shape: (n_uav, 3), raw + (0, -250, 0)
    usv_raw_xyz: np.ndarray        # shape: (n_usv, 3), z 全为 0
    uav_active: np.ndarray         # shape: (n_timeline,), UAV 样本存在时为 True
    uav_row_index: np.ndarray      # 当前帧对应的最后一个 UAV 样本下标
    usv_row_index: np.ndarray      # 当前帧对应的最后一个 USV 样本下标
```

```python
def read_truth_csv(path: Path, required_columns: tuple[str, ...]) -> list[dict[str, float | str]]: ...
def build_player_data(
    uav_rows: list[dict[str, float | str]],
    usv_rows: list[dict[str, float | str]],
    uav_visual_offset: tuple[float, float, float] = (0.0, -250.0, 0.0),
) -> PlayerData: ...
def build_player_figure(
    player_data: PlayerData,
    uav_rows: list[dict[str, float | str]],
    usv_rows: list[dict[str, float | str]],
) -> go.Figure: ...
def write_player_html(
    output_path: Path,
    uav_csv: Path,
    usv_csv: Path,
) -> Path: ...
```

### Task 1：安装唯一依赖，并以测试先行建立真值 CSV 到显示数据的边界

**文件：**

- Create: `chapter3_trajectory_prototype/tests/test_interactive_air_sea_player.py`
- Create: `chapter3_trajectory_prototype/create_interactive_air_sea_player.py`

**Consumes：** 当前的 `uav_representative_truth.csv` 和 `usv_representative_truth.csv` 字段约定。

**Produces：** `read_truth_csv()` 与 `build_player_data()`；后续绘图代码只能使用 `PlayerData`，不再读写原始 CSV。

- [x] **步骤 1：在目标 Python 环境安装 Plotly，并验证版本**

运行：

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m pip install 'plotly>=5.24,<6'
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -c "import plotly; print(plotly.__version__)"
```

预期：第二条命令打印一个 `5.x` 版本；不安装 Dash、Node.js 或任何服务端依赖。

- [x] **步骤 2：先写会失败的数据层测试**

在 `test_interactive_air_sea_player.py` 中先声明一组 `0.0、0.1、0.2 s` 的无人机和无人船最小行数据，并写入以下测试：

```python
def test_build_player_data_preserves_raw_values_and_offsets_only_uav(self):
    player = build_player_data(self.uav_rows, self.usv_rows)
    np.testing.assert_allclose(player.uav_raw_xyz[0], [0.0, 0.0, 100.0])
    np.testing.assert_allclose(player.uav_display_xyz[0], [0.0, -250.0, 100.0])
    np.testing.assert_allclose(player.usv_raw_xyz[0], [0.0, 0.0, 0.0])
    self.assertEqual(self.uav_rows[0]["y_m"], 0.0)

def test_build_player_data_hides_uav_arrow_after_its_last_sample(self):
    player = build_player_data(self.uav_rows, self.usv_rows)
    self.assertEqual(player.timeline_s.tolist(), [0.0, 0.1, 0.2, 0.3])
    self.assertTrue(player.uav_active[2])
    self.assertFalse(player.uav_active[3])
    self.assertEqual(player.uav_row_index[3], 2)

def test_read_truth_csv_rejects_missing_required_column(self):
    with self.assertRaisesRegex(ValueError, "缺少必需字段: vz_mps"):
        read_truth_csv(self.bad_uav_csv, UAV_REQUIRED_COLUMNS)
```

- [x] **步骤 3：先运行数据层测试，确认因模块尚不存在而失败**

运行：

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m unittest chapter3_trajectory_prototype.tests.test_interactive_air_sea_player -v
```

预期：失败原因是 `create_interactive_air_sea_player` 或其公开函数尚不存在，而不是测试数据格式错误。

- [x] **步骤 4：最小实现 CSV 校验和显示数据构建**

在新脚本中实现：

```python
UAV_REQUIRED_COLUMNS = (
    "time_s", "x_m", "y_m", "z_m", "speed_mps", "chi_rad",
    "gamma_rad", "vx_mps", "vy_mps", "vz_mps",
)
USV_REQUIRED_COLUMNS = (
    "time_s", "x_m", "y_m", "speed_mps", "psi_rad", "vx_mps", "vy_mps",
)

def build_player_data(uav_rows, usv_rows, uav_visual_offset=(0.0, -250.0, 0.0)):
    # 对每条轨迹检查从 0 s 起、时间严格递增、采样间隔一致。
    # 公共时间轴从 0 到两条轨迹中较长的终点，按已验证的 dt 生成。
    # 对每个公共时间点保存最近的已到达样本下标；UAV 超出末样本后 active=False。
    # 只复制到 NumPy 显示数组后再加偏移，绝不回写 rows 或 CSV。
```

错误信息必须明确指出：缺失字段名、首个时间不是 `0 s`、时间不严格递增，或两条数据的采样间隔不一致。无人船的 `z` 在显示数组中填 `0.0`。

- [x] **步骤 5：重新运行数据层测试，确认全部通过**

运行：

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m unittest chapter3_trajectory_prototype.tests.test_interactive_air_sea_player -v
```

预期：三个数据层测试全部通过。

### Task 2：以测试先行构建三维 Plotly 场景、时间帧和保留用户镜头的交互

**文件：**

- Modify: `chapter3_trajectory_prototype/create_interactive_air_sea_player.py`
- Modify: `chapter3_trajectory_prototype/tests/test_interactive_air_sea_player.py`

**Consumes：** Task 1 的 `PlayerData` 与原始行中的速度／角度列。

**Produces：** `build_player_figure()`；其 `go.Figure` 可直接导出且具有完整静态环境、帧、播放控件和相机行为。

- [x] **步骤 1：先写会失败的场景与动画测试**

新增以下测试，断言的是用户可见功能而不是 Plotly 私有实现细节：

```python
def test_figure_contains_air_sea_environment_and_player_controls(self):
    figure = build_player_figure(self.player, self.uav_rows, self.usv_rows)
    trace_names = {trace.name for trace in figure.data}
    self.assertIn("水面", trace_names)
    self.assertIn("浅蓝色水体", trace_names)
    self.assertIn("无人机完整参考轨迹", trace_names)
    self.assertIn("无人船完整参考轨迹", trace_names)
    self.assertEqual(figure.layout.scene.uirevision, "unified-air-sea-player-v1")
    self.assertGreaterEqual(len(figure.layout.updatemenus), 1)
    self.assertEqual(figure.layout.sliders[0].currentvalue.prefix, "当前仿真时间：")

def test_figure_has_one_frame_per_common_time_and_hides_finished_uav_arrow(self):
    figure = build_player_figure(self.player, self.uav_rows, self.usv_rows)
    self.assertEqual([frame.name for frame in figure.frames], ["0.0", "0.1", "0.2", "0.3"])
    final_frame = figure.frames[-1]
    uav_arrow = next(trace for trace in final_frame.data if trace.name == "无人机速度方向")
    self.assertFalse(uav_arrow.visible)
```

- [x] **步骤 2：运行场景测试，确认因 `build_player_figure()` 尚未实现而失败**

运行：

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m unittest chapter3_trajectory_prototype.tests.test_interactive_air_sea_player -v
```

预期：新增加的两个测试因缺少绘图函数失败；Task 1 的三个测试仍通过。

- [x] **步骤 3：最小实现静态场景和逐时刻帧**

按固定追踪顺序建立图层：

```text
0 无人机完整参考轨迹      1 无人船完整参考轨迹
2 水面                    3 浅蓝色水体
4 无人机已走轨迹          5 无人船已走轨迹
6 无人机当前位置          7 无人船当前位置
8 无人机速度方向          9 无人船航向/运动方向
```

实现规则：

1. 用 `go.Scatter3d` 画两条完整参考轨迹和两条截至当前时刻的已走轨迹；完整参考轨迹低透明度，已走轨迹为高亮色。
2. 用 `go.Mesh3d` 画 `z=0` 水面以及 `z<0` 的长方体水体；水体颜色为浅蓝色、半透明，范围由两条显示轨迹共同边界加留白得到。`z` 轴范围必须包含水下深度、海面和无人机最高点。
3. 用 `go.Scatter3d` 画当前无人机和无人船标记，并提供包含“原始位置、显示位置、实际速度分量、速度大小”的中文悬浮提示。无人船悬浮提示额外包含 `psi_rad` 换算出的角度。
4. 用 `go.Cone(anchor="tail", sizemode="absolute")` 画两个固定视觉长度的方向箭头。无人机箭头使用单位化 `(vx_mps,vy_mps,vz_mps)`；无人船使用单位化 `(vx_mps,vy_mps,0)`。`uav_active=False` 时将无人机箭头 `visible=False`；无人船全程可见。
5. 每个公共时间点创建一个 `go.Frame`，更新动态索引 `4–9`。帧名统一为一位小数，例如 `"41.0"`。播放和滑条均使用 `Plotly.animate`，拖回任意帧会重建该帧的已走轨迹、位置和箭头，因此可回溯。
6. `layout.scene.uirevision="unified-air-sea-player-v1"`；帧只更新 `data`，不更新 `layout.scene.camera`。默认相机为斜上方总览，`x/y` 轴负方向留白足以让船的 `(0,0,0)` 起点位于画面内部。增加一个 `method="relayout"` 的“恢复默认视角”按钮，把 `scene.camera` 设回 `DEFAULT_CAMERA`。
7. `updatemenus` 同时提供“播放”“暂停”“恢复默认视角”；滑条当前值前缀为“当前仿真时间：”，单位为 `s`。不自动改变用户手动拖动后的镜头。

- [x] **步骤 4：重新运行场景测试，确认全部通过**

运行：

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m unittest chapter3_trajectory_prototype.tests.test_interactive_air_sea_player -v
```

预期：数据层和场景层共五个测试通过。

### Task 3：以测试先行实现离线 HTML 导出、命令行与可复现使用说明

**文件：**

- Modify: `chapter3_trajectory_prototype/create_interactive_air_sea_player.py`
- Modify: `chapter3_trajectory_prototype/tests/test_interactive_air_sea_player.py`
- Modify: `chapter3_trajectory_prototype/README.md`
- Create: `chapter3_trajectory_prototype/output/20260731_130430/air_sea_trajectory_player.html`

**Consumes：** Task 2 的 `build_player_figure()`。

**Produces：** `write_player_html()`、`main()` 和一个能够在 `file://` 环境打开的最终 HTML。

- [x] **步骤 1：先写会失败的离线导出测试**

```python
def test_write_player_html_embeds_plotly_and_never_modifies_inputs(self):
    before_uav = self.uav_csv.read_bytes()
    before_usv = self.usv_csv.read_bytes()
    output_path = self.temp_dir / "air_sea_trajectory_player.html"

    result = write_player_html(output_path, self.uav_csv, self.usv_csv)

    self.assertEqual(result, output_path)
    self.assertTrue(output_path.is_file())
    html = output_path.read_text(encoding="utf-8")
    self.assertIn("Plotly.newPlot", html)
    self.assertIn("plotly.js", html.lower())
    self.assertGreater(len(html), 1_000_000)
    self.assertEqual(self.uav_csv.read_bytes(), before_uav)
    self.assertEqual(self.usv_csv.read_bytes(), before_usv)
```

- [x] **步骤 2：运行导出测试，确认因导出函数不存在而失败**

运行：

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m unittest chapter3_trajectory_prototype.tests.test_interactive_air_sea_player -v
```

预期：只有离线导出测试失败，失败原因是 `write_player_html()` 尚未实现。

- [x] **步骤 3：最小实现离线导出和命令行入口**

实现：

```python
def write_player_html(output_path: Path, uav_csv: Path, usv_csv: Path) -> Path:
    uav_rows = read_truth_csv(uav_csv, UAV_REQUIRED_COLUMNS)
    usv_rows = read_truth_csv(usv_csv, USV_REQUIRED_COLUMNS)
    figure = build_player_figure(build_player_data(uav_rows, usv_rows), uav_rows, usv_rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(output_path, include_plotlyjs=True, full_html=True, auto_open=False)
    return output_path
```

`main()` 用 `argparse` 接收 `--uav-csv`、`--usv-csv` 和 `--output-html` 三个必填参数；成功时只打印最终 HTML 的绝对路径。不要在代码中调用浏览器、写入原 CSV 或假定 `file://` 可以读取外部资源。

- [x] **步骤 4：重新运行全部播放器测试，并生成正式 HTML**

运行：

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m unittest chapter3_trajectory_prototype.tests.test_interactive_air_sea_player -v
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' chapter3_trajectory_prototype\create_interactive_air_sea_player.py `
  --uav-csv chapter3_trajectory_prototype\output\20260731_130430\uav_representative_truth.csv `
  --usv-csv chapter3_trajectory_prototype\output\20260731_130430\usv_representative_truth.csv `
  --output-html chapter3_trajectory_prototype\output\20260731_130430\air_sea_trajectory_player.html
```

预期：全部测试通过，并在指定目录新建非空 HTML；既有 CSV 的 SHA-256 在生成前后不变。

- [x] **步骤 5：更新 README，明确复现命令和展示边界**

在当前 README 的“运行方法”之后新增“交互播放器”小节，原样给出上一步命令，并写明：

- 双击 `air_sea_trajectory_player.html` 即可离线查看；
- “播放”“暂停”“恢复默认视角”和滑条拖动的用法；
- 鼠标可旋转、缩放、平移；播放不会重置手动视角；
- 无人机 `y=-250 m` 为显示层平移，不是原始坐标或滤波输入修改；
- 当前是两条独立代表性真值轨迹的预实验观察工具，不是滤波结果或联合追逃。

### Task 4：独立验收与可视化人工检查

**文件：**

- Verify: `chapter3_trajectory_prototype/output/20260731_130430/air_sea_trajectory_player.html`
- Verify: `chapter3_trajectory_prototype/output/20260731_130430/uav_representative_truth.csv`
- Verify: `chapter3_trajectory_prototype/output/20260731_130430/usv_representative_truth.csv`

**Consumes：** Task 3 的最终 HTML 与原始 CSV。

**Produces：** 可交付验证记录；不新增功能，不改动数据。

- [x] **步骤 1：生成前后核对输入 CSV 的哈希，并确认 HTML 文件大小**

运行：

```powershell
Get-FileHash chapter3_trajectory_prototype\output\20260731_130430\uav_representative_truth.csv -Algorithm SHA256
Get-FileHash chapter3_trajectory_prototype\output\20260731_130430\usv_representative_truth.csv -Algorithm SHA256
Get-Item chapter3_trajectory_prototype\output\20260731_130430\air_sea_trajectory_player.html | Select-Object FullName,Length
```

预期：两份 CSV 的生成前后哈希一致；HTML 存在且大于 `1 MB`。

- [ ] **步骤 2：用浏览器或文件预览进行人工检查**

按下面顺序检查：

1. 打开本地 HTML，确认无人机在水面上方、无人船在 `z=0`，水下为浅蓝色半透明区域；
2. 初始画面中无人船起点不贴在 `x/y` 轴范围的边角；
3. 点击播放到 `41.0 s` 后继续到 `48.0 s`，确认无人机终点不再移动且箭头消失；无人船继续运动；
4. 将滑条从 `48.0 s` 拖回 `10.0 s`，确认两条已走轨迹、位置和箭头均恢复到 `10.0 s`；
5. 手动旋转、缩放或平移后再播放，确认视角不被重置；点击“恢复默认视角”，确认回到斜上方总览；
6. 悬浮到两个目标，确认无人机显示三维速度分量、无人船显示二维速度分量与航向角；确认箭头方向和当前位置附近的速度方向一致。

- [ ] **步骤 3：运行整个预实验测试集合，检查没有破坏既有轨迹原型**

运行：

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m unittest discover -s chapter3_trajectory_prototype\tests -v
```

预期：新增播放器测试和已有轨迹模型测试均通过。

## 计划自检

- 规格的每项要求都有对应任务：离线单 HTML（Task 3）、两条轨迹与空海环境（Task 2）、时间回溯与箭头终止规则（Task 1/2）、镜头保留与恢复（Task 2）、输入不可变和人工验收（Task 3/4）。
- 没有将展示层写成滤波、预测或真实追逃；没有把显示平移回写到原始世界坐标。
- 测试中的函数名、字段名、输出文件名和命令行参数在所有任务中一致。
- 本工作树禁止提交／推送的项目约束已覆盖技能默认的提交建议。
