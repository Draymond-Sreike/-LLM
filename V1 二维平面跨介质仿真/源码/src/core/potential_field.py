"""
===============================================================================
人工势场核心函数

包含：
  - compute_attraction    : 引力加速度（恒定增益，目标吸引）
  - compute_attraction_pd : 引力加速度（PD 控制，目标吸引 + 速度匹配）
  - compute_repulsion     : 斥力加速度（机间避碰）

设计为向量化接口，pos / target 可以是一维 (2,) 或二维 (N, 2)。
===============================================================================
"""

import numpy as np


def compute_attraction(pos, target, gain):
    """
    计算引力加速度（恒定增益版，M1/M2 使用）。

    加速度方向由无人机指向目标，大小等于增益系数。
    天然支持批量计算：pos 和 target 可以是一维或多维数组。

    参数:
        pos    : np.ndarray — 无人机位置，形状 (2,) 或 (N, 2)
        target : np.ndarray — 目标位置，形状 (2,) 或 (N, 2)
        gain   : float — 引力系数

    返回:
        np.ndarray — 引力加速度向量，与 pos 同形状
    """
    direction = target - pos
    distance = np.linalg.norm(direction, axis=-1, keepdims=True)
    safe_dist = np.where(distance > 1e-6, distance, 1.0)
    unit_vector = direction / safe_dist
    return gain * unit_vector


def compute_attraction_pd(pos, vel, target_pos, target_vel, Kp, Kd):
    """
    计算引力加速度（PD 控制版，M3 使用）。

    PD 控制器将无人机引导至移动目标：

        F_att = Kp * (target_pos - pos) + Kd * (target_vel - vel)

    ┌─────────────────────────────────────────────────────────────┐
    │  P 项 (Proportional)                                       │
    │    • 弹簧力，与位置误差成正比                                │
    │    • 距离远 → 拉力强（快速逼近）                              │
    │    • 距离近 → 拉力弱（软着陆，不冲过头）                      │
    │    • 无人机在目标上时力为 0                                  │
    │                                                             │
    │  D 项 (Derivative)                                         │
    │    • 阻尼力，与速度误差成正比                                │
    │    • 接近太快 → 反向减速（防超调/震荡）                      │
    │    • 目标移动 → 自动匹配目标速度（跟踪移动目标）               │
    │    • 速度匹配时力为 0                                       │
    └─────────────────────────────────────────────────────────────┘

    参数:
        pos        : np.ndarray — 无人机位置，形状 (2,)
        vel        : np.ndarray — 无人机速度，形状 (2,)
        target_pos : np.ndarray — 目标位置，形状 (2,)
        target_vel : np.ndarray — 目标速度，形状 (2,)
        Kp         : float — 比例增益（位置误差系数）
        Kd         : float — 微分增益（速度误差/阻尼系数）

    返回:
        np.ndarray — 引力加速度向量，形状 (2,)
    """
    pos_error = target_pos - pos      # 位置误差（指向目标）
    vel_error = target_vel - vel      # 速度误差（目标速度 - 无人机速度）
    return Kp * pos_error + Kd * vel_error


def compute_repulsion(my_pos, all_positions, gain, radius):
    """
    计算斥力加速度（机间避碰）—— 分段式（CSDN 推荐方案）。

    近距段 (d < 0.25*r0): F = k_close / d²     ← 强力反比平方，防穿透
    远距段 (d < r0):     F = k_mid*(1/d-1/r0)  ← 传统线性反比，早预警
    界外 (d >= r0):      F = 0

    两段在 d = 0.25*r0 处连续（k_close 自动计算确保不跳变）。

    参数:
        my_pos        : np.ndarray — 当前无人机位置，形状 (2,)
        all_positions : np.ndarray — 所有无人机位置，形状 (N, 2)
        gain          : float — 中远距斥力系数 k_mid
        radius        : float — 斥力作用半径 r0

    返回:
        np.ndarray — 总斥力加速度向量，形状 (2,)
    """
    total_force = np.zeros(2, dtype=np.float64)
    split_point = 0.25 * radius   # 分段点（默认 20m，当 r0=80）

    for other_pos in all_positions:
        direction = my_pos - other_pos          # 从对方指向自己的向量
        distance = np.linalg.norm(direction)

        if distance < 1e-6:                     # 跳过自己
            continue
        if distance >= radius:                  # 超出作用半径，无斥力
            continue

        if distance < split_point:
            # ---- 近距强力段：F = k_close / d² ----
            # k_close = gain * (1/s0 - 1/r0) * s0²  确保在分界点连续
            # 预计算常量避免重复：F = A / d²
            a = (1.0 / split_point - 1.0 / radius) * (split_point * split_point)
            k_close = gain * a
            magnitude = k_close / (distance * distance)
        else:
            # ---- 远距预警段：F = k * (1/d - 1/r0) ----
            magnitude = gain * (1.0 / distance - 1.0 / radius)

        unit_vector = direction / distance
        total_force += magnitude * unit_vector

    return total_force
