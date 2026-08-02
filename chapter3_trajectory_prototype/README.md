# 第三章敌方目标轨迹预实验原型

这是一个与现有 V1 二维 LLM 仿真完全独立的小型 Python 原型。它的目的不是比较滤波算法，而是先验证：在当前暂定的运动能力边界下，给敌方无人机和无人船下达连续控制指令后，能否生成外观合理、物理连续的真实运动轨迹。

## 当前包含什么

- 敌方无人机：三维位置、速度大小、水平航迹角和航迹倾角；代表轨迹包含加速、水平转弯、爬升和下降。
- 敌方无人船：二维位置、正向速度和航向；代表轨迹包含加速、减速和连续左／右转弯。
- 每个时间步都会记录：真实位置和世界坐标系速度、请求控制、实际执行控制、控制耦合加速度、世界系有限差分加速度，以及所有约束是否通过。
- 程序输出 CSV、PNG 图和 JSON 约束摘要，便于人工检查和后续调整控制表。

## 当前不包含什么

本原型不包含位置量测噪声、普通 KF、EKF、CKF、目标检测、目标识别、障碍物、我方追击无人机、实时逃逸、路径规划或 LLM 指挥。

CSV 中的真实速度、真实航迹方向、控制指令和段切换时刻只用于生成真值和离线检查。未来的滤波器只能读取基于真值位置另行生成的带噪位置，不能读取这些隐藏信息。

## 暂定能力边界

这些数值是“暂定、待预实验验证”的工程设置，不代表某一具体型号，也不能写成通用行业标准。

| 目标 | 约束 |
|---|---|
| 无人机 | 水平速度 ≤ 22 m/s；上升速度 ≤ 7 m/s；下降速度绝对值 ≤ 6 m/s；三维总加速度 ≤ 5 m/s²；水平转弯率绝对值 ≤ 12°/s。 |
| 无人船 | 正向速度 `0–20 m/s`；平面总加速度 ≤ 2 m/s²；转弯率绝对值 ≤ 0.10 rad/s；零侧滑、不倒车。 |

无人机的三项控制是沿航迹加速度、水平转弯率、航迹倾角变化率。它们共同消耗同一个三维机动预算；无人船的前向加速度和转弯率共同消耗同一个平面机动预算。请求超出预算时，代码按同一比例缩小实际执行控制，而不是分别把两项都取到最大。

严格纯垂直无人机真值按 `gamma = +pi/2` 或 `-pi/2` 记录，并统一令 `chi = 0`。这是消除水平角不唯一性的数值记录约定，不表示它沿 `+x` 水平方向飞行。

## 运行方法

在工程根目录运行：

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' chapter3_trajectory_prototype\generate_preliminary_trajectories.py
```

每次运行都会新建一个 `chapter3_trajectory_prototype/output/时间戳/` 目录，不覆盖旧的预实验结果。

运行自动测试：

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m unittest discover -s chapter3_trajectory_prototype\tests -v
```

## 交互播放器

播放器用于查看当前代表性真值轨迹的外观、运动方向和约束是否合理。它不是滤波结果图、未来位置预测图或完整联合追逃仿真。

首次使用需在同一 Python 环境安装 Plotly：

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' -m pip install 'plotly>=5.24,<6'
```

用当前代表性真值 CSV 生成离线播放器：

```powershell
& 'C:\Users\64183\miniconda3\envs\uav-llm-sim-c\python.exe' chapter3_trajectory_prototype\create_interactive_air_sea_player.py `
  --uav-csv chapter3_trajectory_prototype\output\20260731_130430\uav_representative_truth.csv `
  --usv-csv chapter3_trajectory_prototype\output\20260731_130430\usv_representative_truth.csv `
  --output-html chapter3_trajectory_prototype\output\20260731_130430\air_sea_trajectory_player.html
```

生成后双击 `air_sea_trajectory_player.html` 即可离线查看，无需启动服务器或再读取 CSV。播放器提供：

- 一个“播放／暂停”切换键和时间滑条；拖回任意时刻可回溯两条已走轨迹、当前位置和方向箭头；
- 鼠标旋转、缩放、平移三维视角；从暂停位置续播时会重绘动态轨迹、目标和方向箭头，动画帧本身不设置相机，`scene.uirevision` 用于保留手动调整的镜头；“恢复默认视角”可回到斜上方总览；
- 无人机和无人船各用一条短彩色方向线段及末端小箭头尖端表示运动方向；它们不是机身姿态，长度也不表示实际速度大小；
- `z=0` 的半透明水面和其下方的浅蓝色水体。

无人机在播放器中额外沿 `y` 轴平移 `-250 m`，只为了不与独立生成的无人船预实验轨迹重叠。该平移不会改写 CSV，也不是滤波输入、论文世界坐标或后续章节接口的改变。无人机样本在 `41 s` 结束后保留终点标记并隐藏方向箭头；无人船继续到 `48 s`。

## 输出文件

每次运行输出以下文件：

- `uav_representative_truth.csv`：无人机真值状态、世界系速度、三项控制和约束核验。
- `usv_representative_truth.csv`：无人船真值状态、世界系速度、两项控制和约束核验。
- `uav_trajectory_3d.png`、`uav_horizontal_projection.png`：无人机轨迹图。
- `uav_velocity_components.png`、`uav_control_comparison.png`：无人机速度与控制图。
- `usv_trajectory.png`、`usv_velocity_components.png`、`usv_control_comparison.png`：无人船轨迹、速度与控制图。
- `constraint_summary.json`：每条代表轨迹的样本数、总时长、最大实际速度、最大实际加速度、最大转弯率和是否全部满足约束。

## 后续怎样接入第三章

这一步生成的是“真值层”。下一步若开始第三章滤波开发，应在真值位置上单独叠加位置量测误差，形成带噪位置序列；普通 KF 与 EKF 只能读取这些带噪位置。每次新位置到达后，滤波器对外输出的是校正后的当前估计位置与世界坐标系速度，供第四章读取；本原型中的真实速度和控制信息不能越过该接口。
