# 一对一冻结基线（2026-09-14）

本目录中的一对一基线已经冻结，用于后续“单组对单目标”和正式多对多迁移时的对照。冻结后不再修改既有一对一入口、参数、测试和已验收回放；后续功能通过新入口和新输出目录实现。

## 冻结场景

- 我方打击兵：`FUAV-G2-ST1`
- 敌方目标：`EUAV-T1`
- 全局路径：三维 A*
- A* 跟踪：三维路径投影点 P，加沿路径弧长前视 `100 m` 的滚动参考点 Q；Q 真实参与控制
- 末端阶段：保留既有近距人工势场切换与统一环境安全层
- 敌机速度：保留低于我方的既有速度上限
- 敌机线加速度：与我方一致
- 敌机姿态运动上限：我方对应上限的 `50%`
- 角点脱困：两阶段三维向内通道，并使用几何迟滞保持脱困状态
- 碰撞：普通打击兵与敌机在相邻真值帧间的连续三维最小距离不大于 `1 m` 时双方互毁，并从地图消失
- 仿真最长时间：`300 s`；若提前成功则立即结束

## 运行入口

主入口为：

`run_los_lookahead_control_pair.py`

从本目录执行已冻结的五分钟上限组合：

```powershell
python -B -c "from pathlib import Path; from run_los_lookahead_control_pair import run_experiment; result = run_experiment(duration_s=300.0, output_parent=Path('los_lookahead_enemy_half_attitude_corner_escape_5min_runs'), enemy_half_attitude=True, enemy_corner_escape=True); raise SystemExit(result['exit_code'])"
```

聚焦回归：

```powershell
python -B test_los_lookahead_control_pair.py -v
```

运行依赖 Python 3.10 或更高版本及 NumPy。

## 已验收结果

已验收目录：

`los_lookahead_enemy_half_attitude_corner_escape_5min_runs/20260914-182858-201313/chapter4-20260824-e6a2f90b305f/`

主要回放：

`chapter4_replay_los_q_control_speed_layout.html`

该次运行在 `121.694361 s` 发生 `FUAV-G2-ST1` 与 `EUAV-T1` 的有效碰撞，并在 `121.7 s` 以 `termination=success` 结束。`los_lookahead_control_manifest.json` 与 `manifest.json` 分别保存增强回放链和基础运行产物的 SHA-256。

## 迁移边界

单组与多对多版本可以复用本基线的 Q 前视控制、敌机参数、角点脱困和碰撞语义，但不得反向改写本冻结入口或历史产物。迁移后必须单独验证编队跟随、`450 m` 交接、唯一主攻、候补接替、侦察兵 `150 m` 定距跟踪，以及五个单位的同步回放。
