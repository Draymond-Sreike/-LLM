# 第三章敌方目标轨迹预实验原型 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不改动 V1 主程序的前提下，生成受运动学约束的敌方无人机三维轨迹和敌方无人船二维轨迹，并导出可人工检查的 CSV、PNG 与 JSON 摘要。

**Architecture:** 新建独立目录 `chapter3_trajectory_prototype/`。`trajectory_models.py` 只负责单步状态推进、控制约束和约束核验；`representative_profiles.py` 只保存可编辑的分段控制指令；运行脚本负责把控制表展开为连续真值、写出文件和绘图。任何真值速度、实际控制、机动切换均只写入真值 CSV，不向后续滤波器提供。

**Tech Stack:** Python 3.12（`C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe`）、NumPy、Matplotlib、CSV/JSON 标准库、`unittest`。

## Global Constraints

- 只创建或修改 `chapter3_trajectory_prototype/`、本计划及其已有设计说明；禁止改动 `V1 二维平面跨介质仿真/`。
- 当前工作树是 detached HEAD 且包含用户已有改动；不得清理、回退、暂存、提交、推送或同步。
- 时间步固定为 `dt=0.1 s`；坐标使用 `x,y` 水平、`z` 向上，水平角从 `+x` 向 `+y` 为正。
- 无人机能力包暂定为：水平速度不超过 `22 m/s`，上升不超过 `7 m/s`，下降绝对值不超过 `6 m/s`，三维总加速度不超过 `5 m/s²`，水平转弯率不超过 `12°/s`。
- 无人船能力包暂定为：`0<=s<=20 m/s`，平面总加速度不超过 `2 m/s²`，转弯率绝对值不超过 `0.10 rad/s`；零侧滑、只正向航行、不倒车。
- 无人机严格纯垂直真值的记录约定为 `gamma=±pi/2, chi=0`；这只是数值记录约定。
- 此阶段不实现量测噪声、KF/EKF/CKF、目标识别、障碍物、追击、实时逃逸、LLM 或多步未来预测。
- 每次运行写入新的时间戳子目录，绝不删除或覆盖旧预实验结果。

---

## File structure

```text
chapter3_trajectory_prototype/
├─ __init__.py
├─ trajectory_models.py
├─ representative_profiles.py
├─ generate_preliminary_trajectories.py
├─ README.md
├─ tests/
│  ├─ __init__.py
│  └─ test_trajectory_models.py
└─ output/                         # 仅由运行脚本创建时间戳子目录
```

| File | Responsibility |
|---|---|
| `trajectory_models.py` | 定义状态、控制、能力边界、单步推进、速度换算和约束核验。 |
| `representative_profiles.py` | 定义无人机和无人船的代表性分段控制表，不做积分或文件写入。 |
| `generate_preliminary_trajectories.py` | 展开控制表，生成真值样本，导出 CSV、PNG、JSON。 |
| `tests/test_trajectory_models.py` | 用真实模型函数检验控制缩放、速度上限、正向航行和纯垂直记录。 |
| `README.md` | 说明运行命令、变量意义、输出边界和不能作为滤波器输入的数据。 |

## Shared interfaces

```python
@dataclass(frozen=True)
class UavState:
    x: float; y: float; z: float
    speed: float; chi: float; gamma: float

@dataclass(frozen=True)
class UavControl:
    acceleration: float
    chi_rate: float
    gamma_rate: float

@dataclass(frozen=True)
class UsvState:
    x: float; y: float; speed: float; psi: float

@dataclass(frozen=True)
class UsvControl:
    acceleration: float
    turn_rate: float

advance_uav(state: UavState, request: UavControl, dt: float) -> (UavState, diagnostics)
advance_usv(state: UsvState, request: UsvControl, dt: float) -> (UsvState, diagnostics)
uav_velocity(state: UavState) -> numpy.ndarray
usv_velocity(state: UsvState) -> numpy.ndarray
```

`dict` 诊断数据必须至少包含请求控制、实际控制、控制耦合加速度、有限差分世界系加速度、速度／转弯率约束值与每项布尔核验结果；生成器直接将其写入 CSV。

### Task 1: 建立测试入口并证明缺失实现会失败

**Files:**
- Create: `chapter3_trajectory_prototype/__init__.py`
- Create: `chapter3_trajectory_prototype/tests/__init__.py`
- Create: `chapter3_trajectory_prototype/tests/test_trajectory_models.py`
- Test: `chapter3_trajectory_prototype/tests/test_trajectory_models.py`

**Interfaces:**
- Consumes: 上述 `UavState`、`UavControl`、`UsvState`、`UsvControl` 与 `advance_*` 接口。
- Produces: 对后续模型实现的可重复、行为导向约束测试。

- [ ] **Step 1: 写入第一个失败测试：无人机的组合控制必须被缩放到总加速度限制内。**

```python
def test_uav_scales_combined_control_and_preserves_all_limits(self):
    state = UavState(0.0, 0.0, 100.0, 20.0, 0.0, 0.0)
    request = UavControl(5.0, math.radians(30.0), 0.5)

    next_state, info = advance_uav(state, request, 0.1)

    self.assertLessEqual(info["executed_control_accel_mps2"], 5.0 + 1e-9)
    self.assertLessEqual(info["world_accel_mps2"], 5.0 + 1e-9)
    self.assertLessEqual(info["horizontal_speed_mps"], 22.0 + 1e-9)
    self.assertLessEqual(info["climb_speed_mps"], 7.0 + 1e-9)
    self.assertLessEqual(info["descent_speed_mps"], 6.0 + 1e-9)
    self.assertLessEqual(abs(info["executed_chi_rate_radps"]), math.radians(12.0) + 1e-9)
    self.assertTrue(info["all_constraints_ok"])
```

此测试可捕捉的错误：忘记把加速、爬升方向变化和转弯消耗合并计算；或只限制速度、不限制真实单步速度变化。

- [ ] **Step 2: 运行测试，确认其因为模块尚不存在而失败。**

Run:

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m unittest discover -s chapter3_trajectory_prototype/tests -v
```

Expected: `ModuleNotFoundError: No module named 'trajectory_models'`，而不是语法错误。

- [ ] **Step 3: 在同一测试文件中补充第二个失败测试：严格纯垂直记录必须消除无意义的 `chi`。**

```python
def test_uav_pure_vertical_truth_records_chi_as_zero(self):
    state = UavState(0.0, 0.0, 100.0, 6.0, 1.2, math.pi / 2)

    next_state, info = advance_uav(state, UavControl(0.0, 0.0, 0.0), 0.1)

    self.assertAlmostEqual(next_state.chi, 0.0, places=12)
    self.assertAlmostEqual(info["vx_mps"], 0.0, places=9)
    self.assertAlmostEqual(info["vy_mps"], 0.0, places=9)
    self.assertAlmostEqual(info["vz_mps"], 6.0, places=9)
```

此测试可捕捉的错误：把纯垂直时历史遗留的水平角误记为真实航迹方向。

- [ ] **Step 4: 在同一测试文件中补充无人船失败测试。**

```python
def test_usv_scales_acceleration_and_turning_as_one_budget(self):
    state = UsvState(0.0, 0.0, 20.0, 0.0)
    request = UsvControl(2.0, 0.10)

    next_state, info = advance_usv(state, request, 0.1)

    self.assertGreaterEqual(next_state.speed, 0.0)
    self.assertLessEqual(next_state.speed, 20.0 + 1e-9)
    self.assertLessEqual(info["executed_control_accel_mps2"], 2.0 + 1e-9)
    self.assertLessEqual(info["world_accel_mps2"], 2.0 + 1e-9)
    self.assertLessEqual(abs(info["executed_turn_rate_radps"]), 0.10 + 1e-9)
    self.assertTrue(info["all_constraints_ok"])

def test_usv_braking_never_creates_reverse_motion(self):
    state = UsvState(0.0, 0.0, 0.05, 0.0)

    next_state, info = advance_usv(state, UsvControl(-10.0, 0.0), 0.1)

    self.assertGreaterEqual(next_state.speed, 0.0)
    self.assertTrue(info["forward_motion_ok"])
```

此测试可捕捉的错误：分别饱和加速与转弯，或允许负速度倒车。

- [ ] **Step 5: 再次运行测试，确认它们因尚未实现的接口而失败。**

Run: 同 Step 2。

Expected: 导入错误或 `NameError` 明确指出模型接口仍不存在；不得在此步骤先写生产代码。

### Task 2: 实现可核验的无人机和无人船单步真值模型

**Files:**
- Create: `chapter3_trajectory_prototype/trajectory_models.py`
- Modify: `chapter3_trajectory_prototype/tests/test_trajectory_models.py`
- Test: `chapter3_trajectory_prototype/tests/test_trajectory_models.py`

**Interfaces:**
- Consumes: Task 1 的状态、控制与测试约束。
- Produces: `advance_uav()`、`advance_usv()`、速度换算和每一步 CSV 所需诊断字段。

- [ ] **Step 1: 实现可复用的角度与速度辅助函数。**

```python
def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi

def uav_velocity(state: UavState) -> np.ndarray:
    horizontal = state.speed * math.cos(state.gamma)
    return np.array([
        horizontal * math.cos(state.chi),
        horizontal * math.sin(state.chi),
        state.speed * math.sin(state.gamma),
    ], dtype=float)
```

无人船速度函数返回 `[s*cos(psi), s*sin(psi)]`。纯垂直无人机在水平速度小于 `1e-10 m/s` 时统一输出 `chi=0`。

- [ ] **Step 2: 按共同缩放规则实现无人机推进。**

1. 先将请求的水平转弯率裁到 `±12°/s`；
2. 计算 `sqrt(a_v^2 + (v*omega_gamma)^2 + (v*cos(gamma)*omega_chi)^2)`；
3. 若该值大于 `5`，对三项控制施加同一个比例系数；
4. 用缩放后的控制形成世界系速度变化，先更新速度再更新位置；
5. 对水平速度、爬升速度、下降速度作几何投影裁剪，并以二分缩放兜底，保证有限差分世界系加速度仍不超过 `5 m/s²`；
6. 从最终世界系速度重建 `speed, chi, gamma`，并记录请求／实际控制、两种加速度及每个约束标志。

速度限制投影的核心为：

```python
horizontal = candidate_velocity[:2]
horizontal_norm = np.linalg.norm(horizontal)
if horizontal_norm > limits.max_horizontal_speed:
    horizontal *= limits.max_horizontal_speed / horizontal_norm
candidate_velocity = np.array([
    horizontal[0], horizontal[1],
    np.clip(candidate_velocity[2], -limits.max_descent_speed, limits.max_climb_speed),
])
```

- [ ] **Step 3: 按共同缩放规则实现无人船推进。**

1. 先将请求转弯率裁到 `±0.10 rad/s`；
2. 计算 `sqrt(a_s^2 + (s*r)^2)`；
3. 超过 `2` 时对 `a_s` 和 `r` 施加同一个比例系数；
4. 更新速度、航向和世界系速度；速度投影到 `[0,20]`，绝不返回负速度；
5. 用有限差分世界系速度核验平面总加速度，必要时以共同缩放二分兜底；
6. 记录实际控制、耦合加速度、世界系加速度和全部约束标志。

- [ ] **Step 4: 运行模型测试，确认全部通过。**

Run:

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m unittest discover -s chapter3_trajectory_prototype/tests -v
```

Expected: 4 个测试通过，且没有任何越界警告或随机性依赖。

- [ ] **Step 5: 做一次小型变异检查。**

临时把无人船共同加速度判断改为只使用 `abs(a_s)`，运行 `test_usv_scales_acceleration_and_turning_as_one_budget`，确认其失败；随后立即恢复正确实现并重跑所有测试。该检查不提交、不保留在工作树中。

### Task 3: 添加代表性控制剖面并生成连续真值样本

**Files:**
- Create: `chapter3_trajectory_prototype/representative_profiles.py`
- Modify: `chapter3_trajectory_prototype/tests/test_trajectory_models.py`
- Test: `chapter3_trajectory_prototype/tests/test_trajectory_models.py`

**Interfaces:**
- Consumes: `advance_uav()`、`advance_usv()`。
- Produces: `build_uav_profile(dt)`、`build_usv_profile(dt)`、`simulate_uav_profile(profile, dt)` 和 `simulate_usv_profile(profile, dt)`。

- [ ] **Step 1: 写入失败测试：控制表展开的时间连续，且两类样本都有明确机动。**

```python
def test_representative_profiles_generate_continuous_samples(self):
    uav = simulate_uav_profile(build_uav_profile(0.1), 0.1)
    usv = simulate_usv_profile(build_usv_profile(0.1), 0.1)

    self.assertGreater(len(uav), 100)
    self.assertGreater(len(usv), 100)
    self.assertTrue(all(b["time_s"] > a["time_s"] for a, b in zip(uav, uav[1:])))
    self.assertGreater(max(abs(row["executed_chi_rate_radps"]) for row in uav), 0.0)
    self.assertGreater(max(abs(row["executed_turn_rate_radps"]) for row in usv), 0.0)
```

该测试可捕捉的错误：分段时长与 `dt` 不整除、控制表没有真正被积分，或“代表轨迹”误生成成直线。

- [ ] **Step 2: 运行测试，确认它因剖面模块尚不存在而失败。**

Run: 同 Task 2 Step 4。

Expected: `ModuleNotFoundError: No module named 'representative_profiles'`。

- [ ] **Step 3: 实现可读的分段控制表。**

无人机从已升空高度 `z=100 m`、水平速度 `10 m/s` 开始，控制表覆盖：平滑加速、持续水平转弯并缓慢爬升、减速反向转弯、下降并恢复直飞。无人船从 `s=8 m/s` 开始，控制表覆盖：加速、连续左转、减速并右转、再次加速转向。所有段的持续时间必须是 `0.1 s` 的整数倍，且不主动设计严格悬停或原地转向。

- [ ] **Step 4: 实现样本展开函数。**

每个样本使用统一字段：`time_s`、状态、世界系速度、请求控制、实际控制、约束诊断、`segment_label`。第一个样本为 `t=0` 初始真值行，控制与加速度为零；后续每个 `dt` 使用当前段控制推进一次。任一约束为假时抛出 `RuntimeError`，避免悄悄输出无效轨迹。

- [ ] **Step 5: 运行全部测试，确认剖面样本连续并均通过约束核验。**

Run: 同 Task 2 Step 4。

Expected: 至少 5 个测试通过。

### Task 4: 导出 CSV、图形和可读运行说明

**Files:**
- Create: `chapter3_trajectory_prototype/generate_preliminary_trajectories.py`
- Create: `chapter3_trajectory_prototype/README.md`
- Modify: `chapter3_trajectory_prototype/tests/test_trajectory_models.py`
- Test: `chapter3_trajectory_prototype/tests/test_trajectory_models.py`

**Interfaces:**
- Consumes: Task 3 的样本列表，且每行带完整真值与约束诊断。
- Produces: 每次运行一个新的 `output/YYYYMMDD_HHMMSS/`，包含两份 CSV、六张 PNG、一个 JSON 摘要。

- [ ] **Step 1: 写入失败测试：导出结果必须包含两类 CSV 与机器可读约束摘要。**

```python
def test_export_writes_truth_csvs_and_constraint_summary(self):
    with tempfile.TemporaryDirectory() as temp_dir:
        output_dir = generate_all_outputs(Path(temp_dir), timestamped=False)

        self.assertTrue((output_dir / "uav_representative_truth.csv").is_file())
        self.assertTrue((output_dir / "usv_representative_truth.csv").is_file())
        summary = json.loads((output_dir / "constraint_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(summary["uav"]["all_constraints_ok"])
        self.assertTrue(summary["usv"]["all_constraints_ok"])
```

此测试可捕捉的错误：运行脚本只画图却没有保存可用于后续量测层的真值数据，或忽略了约束核验结果。

- [ ] **Step 2: 运行测试，确认它因运行／导出模块尚不存在而失败。**

Run: 同 Task 2 Step 4。

Expected: `ModuleNotFoundError: No module named 'generate_preliminary_trajectories'`。

- [ ] **Step 3: 实现导出和绘图。**

必须输出：

- `uav_representative_truth.csv`：时间、`x,y,z,Vx,Vy,Vz,speed,chi,gamma`、三项请求控制、三项实际控制、加速度／速度／转弯率诊断与约束布尔列；
- `usv_representative_truth.csv`：时间、`x,y,Vx,Vy,speed,psi`、两项请求控制、两项实际控制、加速度／速度／转弯率诊断与约束布尔列；
- `uav_trajectory_3d.png`、`uav_horizontal_projection.png`、`uav_velocity_components.png`、`uav_control_comparison.png`；
- `usv_trajectory.png`、`usv_velocity_components.png`、`usv_control_comparison.png`；
- `constraint_summary.json`：每类目标的样本数、总时长、最大实际速度、最大实际加速度、最大转弯率以及 `all_constraints_ok`。

所有 Matplotlib 图必须使用非交互式 `Agg` 后端；不显示窗口。

- [ ] **Step 4: 在 README 中写明运行、文件含义和后续边界。**

README 必须给出以下命令：

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' chapter3_trajectory_prototype\generate_preliminary_trajectories.py
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m unittest discover -s chapter3_trajectory_prototype\tests -v
```

并用中文解释：真值轨迹、请求控制、实际执行控制、速度上限、总加速度、转弯率；明确指出 CSV 中的真值速度和控制指令只能用于轨迹生成与离线评价，不能送给未来滤波器。

- [ ] **Step 5: 运行全部自动测试和端到端生成命令。**

Run:

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m unittest discover -s chapter3_trajectory_prototype/tests -v
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' chapter3_trajectory_prototype/generate_preliminary_trajectories.py
```

Expected: 所有测试通过；脚本打印新输出绝对路径和两类目标的约束摘要；输出目录含 2 份 CSV、7 张 PNG 和 1 份 JSON。

### Task 5: 交付前核验

**Files:**
- Verify: `chapter3_trajectory_prototype/`
- Verify: `V1 二维平面跨介质仿真/`（只读，确认未改动）

- [ ] **Step 1: 检查新文件清单和 Git 差异。**

Run:

```powershell
git status --short
git diff --name-only -- 'V1 二维平面跨介质仿真'
```

Expected: 新增或修改只位于 `chapter3_trajectory_prototype/`、`docs/superpowers/plans/` 和此前已有的用户文档；V1 路径没有本轮新增差异。

- [ ] **Step 2: 打开生成的关键 PNG 进行人工视觉检查。**

核对轨迹连续、无人机确有水平转弯及升降、无人船确有连续转弯，图中没有明显位置跳变或 NaN／Inf。

- [ ] **Step 3: 重新运行完整测试和生成命令，再报告结果。**

不得仅依据代码阅读或旧一次运行宣称完成。报告中将暂定能力参数与已验证事实分开，并说明下一轮需要由用户和师兄根据图形决定是否调整参数或控制剖面。
