#!/usr/bin/env python3
"""
===============================================================================
里程碑3（M3）：完整游戏逻辑 — 无人机追击摧毁移动目标

功能：
  - 20 架无人机 vs 6 个移动目标
  - 目标在战场内随机移动并反弹边界
  - 跨介质速度：空中 45 m/s (Y<1000)，水下 20 m/s (Y>=1000)
  - 目标生命值 (HP 1-3)，需多次撞击摧毁
  - 撞击后无人机自毁，目标扣血
  - 胜负判定：全部目标摧毁=胜利，全部无人机自毁=失败
  - 机间碰撞检测（保留 M2）+ 撞击事件
  - 实时动画 + 碰撞闪烁 + 撞击标记

用法：
  python milestones/m3_game_logic.py              # 默认：实时绘图
  python milestones/m3_game_logic.py --no-plot    # 仅控制台输出
  python milestones/m3_game_logic.py --export-gif # 导出 GIF
===============================================================================
"""

import sys
import os
import time
import shutil
import json
import math
import re
import urllib.error
import urllib.request
from datetime import datetime
import numpy as np

# 将项目根目录加入 path
sys.path.insert(0, os.path.dirname(__file__))

from src.core.potential_field import compute_attraction_pd, compute_repulsion

# ==============================================================================
# M3 仿真参数 — 团队架构版
# ==============================================================================
DT = 0.05                      # 时间步长
MAX_STEPS = 8000               # 最大仿真步数

# 输出文件命名
# 默认每次运行自动追加时间戳，避免覆盖上一次的 csv/mp4/gif。
# 如果想手动标记一次实验，把 OUTPUT_RUN_NAME 改成例如 "baseline_demo1"。
OUTPUT_RUN_NAME = ""
OUTPUT_AUTO_TIMESTAMP = True
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
OUTPUT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '\u8f93\u51fa\u7ed3\u679c'))
_OUTPUT_RUN_STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

LOCAL_LLM_MODEL = 'qwen2.5:7b'
LLM_MODEL = LOCAL_LLM_MODEL
LLM_BASE_URL = os.environ.get('UAV_LLM_BASE_URL', 'http://localhost:11434').rstrip('/')
LLM_KEEP_ALIVE = os.environ.get('UAV_LLM_KEEP_ALIVE', '30m')
LLM_COMMAND_INTERVAL = 800
LLM_FIXED_APPLY_DELAY_SECONDS = 4.0
LLM_FIXED_APPLY_DELAY_STEPS = int(math.ceil(LLM_FIXED_APPLY_DELAY_SECONDS / DT))
LLM_RECENT_HIT_WINDOW = 800
LLM_RECENT_MOVE_LIMIT = 3
LLM_TIMEOUT_SECONDS = 180
LLM_NUM_CTX = 4096
LLM_WARMUP_NUM_PREDICT = 48
LLM_DECISION_NUM_PREDICT = 256
LLM_CANDIDATE_REASSIGNMENT_LIMIT = 5
LLM_WARMUP_FILE = os.path.join(SCRIPT_DIR, 'llm_commander_warmup.md')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _sanitize_output_label(label):
    """清理文件名标签，避免 Windows 文件名非法字符。"""
    bad_chars = '<>:"/\\|?*'
    cleaned = ''.join('_' if ch in bad_chars else ch for ch in label.strip())
    return cleaned.replace(' ', '_')


def make_output_filename(stem, suffix):
    """生成本次运行的输出文件名。"""
    label = _sanitize_output_label(OUTPUT_RUN_NAME)
    if not label and OUTPUT_AUTO_TIMESTAMP:
        label = _OUTPUT_RUN_STAMP
    filename = f"{stem}_{label}{suffix}" if label else f"{stem}{suffix}"
    return os.path.join(OUTPUT_DIR, filename)

# PD 控制
KP = 0.03                      # PD 比例增益
KD = 0.25                      # PD 微分增益

# 人工势场
REPULSIVE_GAIN = 40.0          # 斥力系数（中远距；近距自动 1/d²）
REPULSIVE_RADIUS = 80.0        # 斥力作用半径（米）

# 速度（跨介质）
MEDIUM_BOUNDARY = 1000.0       # 介质分界线 Y 坐标
SCOUT_SPEED_AIR = 25.0         # 侦察机空中速度
SCOUT_SPEED_WATER = 12.0       # 侦察机水下速度
STRIKER_SPEED_AIR = 45.0       # 打击机空中速度
STRIKER_SPEED_WATER = 20.0     # 打击机水下速度

# 打击机行为
STRIKE_DETECTION_RANGE = 350.0 # 打击机自主探测目标范围
FOLLOW_DISTANCE = 200.0        # 打击机跟随侦察机的距离
COLLISION_DISTANCE = 15.0      # 撞击目标距离阈值

# 攻击通道分配：每个目标同时只允许 1 架打击机进入终端撞击通道。
ATTACK_HOLD_DISTANCE = 140.0        # 未授权打击机在目标外侧等待距离
TERMINAL_ATTACK_RANGE = 120.0       # 授权打击机进入终端段后的控制强化范围
TERMINAL_ATTRACTION_SCALE = 1.8     # 终端段目标吸引增强
TERMINAL_REPULSION_SCALE = 0.25     # 终端段斥力削弱，避免被同伴斥力挡住

# 爆炸参数
STRIKER_EXPLOSION_RANGE = 50.0 # 打击机爆炸/互毁范围
SCOUT_EXPLOSION_RANGE = 50.0   # 侦察机实体/爆炸范围
SCOUT_KILL_RADIUS = 50.0       # 侦察机互毁距离（= 机身范围）

# 目标
TARGET_SPEED = 10.0            # 目标移动速度（米/秒）

# 战场边界
BOUNDARY_MIN = np.array([0.0, 0.0])
BOUNDARY_MAX = np.array([2000.0, 2000.0])

# 数量
N_DRONES = 20
N_TARGETS = 6

# ==== 团队架构 ====
# 5 组，每组 1 侦察机 + 3 打击机
# 侦察机: 0, 4, 8, 12, 16  |  打击机: 其余
GROUPS = [
    {'scout_id': 0,  'strike_ids': [1, 2, 3],    'target_id': 0},
    {'scout_id': 4,  'strike_ids': [5, 6, 7],    'target_id': 1},
    {'scout_id': 8,  'strike_ids': [9, 10, 11],  'target_id': 2},
    {'scout_id': 12, 'strike_ids': [13, 14, 15], 'target_id': 3},
    {'scout_id': 16, 'strike_ids': [17, 18, 19], 'target_id': 4},
]

# 构建快速查询表
SCOUT_IDS = {g['scout_id'] for g in GROUPS}
STRIKER_IDS = set(range(N_DRONES)) - SCOUT_IDS
DRONE_TYPE = {}  # 'scout' or 'striker'
for sid in SCOUT_IDS:
    DRONE_TYPE[sid] = 'scout'
for sid in STRIKER_IDS:
    DRONE_TYPE[sid] = 'striker'

TARGET_COLORS = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
DRONE_COLOR = {}  # 同组同色 = 目标颜色
for g in GROUPS:
    c = TARGET_COLORS[g['target_id']]
    DRONE_COLOR[g['scout_id']] = c
    for sid in g['strike_ids']:
        DRONE_COLOR[sid] = c


def get_max_speed(drone_id, y_pos):
    """跨介质速度上限。"""
    dtype = DRONE_TYPE[drone_id]
    if y_pos >= MEDIUM_BOUNDARY:  # 空中
        return SCOUT_SPEED_AIR if dtype == 'scout' else STRIKER_SPEED_AIR
    else:  # 水下
        return SCOUT_SPEED_WATER if dtype == 'scout' else STRIKER_SPEED_WATER


# 无人机初始分布区域（左半区，按团队分片避免开局互毁）
DRONE_START_ZONES = [
    {'x': (50, 300), 'y': (50, 400)},      # G0: 左上角
    {'x': (450, 750), 'y': (50, 400)},     # G1: 右上角(左半区内)
    {'x': (50, 300), 'y': (800, 1200)},    # G2: 左中
    {'x': (450, 750), 'y': (800, 1200)},   # G3: 右中
    {'x': (50, 750), 'y': (1600, 1950)},   # G4: 底部宽区
]

# 固定目标初始位置
TARGET_START_POSITIONS = np.array([
    [1300.0,  500.0],
    [1650.0,  500.0],
    [1900.0,  500.0],
    [1300.0, 1500.0],
    [1650.0, 1500.0],
    [1900.0, 1500.0],
], dtype=np.float64)

# 目标生命值（固定）
TARGET_HP = [1, 1, 2, 2, 3, 3]
FIXED_TARGET_ANGLES_DEG = [-142.937593, -144.712747, -158.512458, -154.101149, 3.565970, 21.765235]

# 可视化参数
EXPLOSION_CIRCLE_ALPHA = 0.2   # 爆炸范围圆圈透明度
FOLLOW_CIRCLE_ALPHA = 0.2      # 跟随范围虚线圆圈透明度
DRONE_LABEL_FONTSIZE = 12       # 无人机编号字体大小
TARGET_HP_FONTSIZE = 13        # 目标HP字体大小

# 输出频率
LOG_INTERVAL = 100
PLOT_INTERVAL = 30        # 动画帧间隔（8000步→267帧）

# ==============================================================================
# 运动学函数（同 M1/M2）
# ==============================================================================

def update_motion(pos, vel, acc, dt, max_speed):
    """根据加速度更新速度和位置，并限制最大速度。"""
    new_vel = vel + acc * dt
    speed = np.linalg.norm(new_vel, axis=-1, keepdims=True)
    scale = np.where(speed > max_speed, max_speed / speed, 1.0)
    new_vel = new_vel * scale
    new_pos = pos + new_vel * dt
    return new_pos, new_vel


# ==============================================================================
# 仿真引擎 — 团队架构版
# ==============================================================================

def _compute_follow_target(scout_pos, scout_vel, follow_dist, striker_id):
    """计算打击机跟随侦察机的编队目标点（固定方位角，不随机跳动）。"""
    base_angle = (striker_id * 2.4) % (2 * np.pi)
    if np.linalg.norm(scout_vel) < 0.1:
        offset = np.array([np.cos(base_angle), np.sin(base_angle)]) * follow_dist
    else:
        unit_vel = scout_vel / np.linalg.norm(scout_vel)
        rel_angle = base_angle - np.pi
        offset = np.array([
            np.cos(rel_angle) * unit_vel[0] - np.sin(rel_angle) * unit_vel[1],
            np.sin(rel_angle) * unit_vel[0] + np.cos(rel_angle) * unit_vel[1],
        ]) * follow_dist
    return scout_pos + offset


def _compute_wait_slot(target_pos, target_vel, striker_id, hold_distance):
    """计算未授权打击机的目标外侧等待槽位。"""
    speed = np.linalg.norm(target_vel)
    if speed > 1e-6:
        forward = target_vel / speed
    else:
        base_angle = (striker_id * 1.618) % (2 * np.pi)
        forward = np.array([np.cos(base_angle), np.sin(base_angle)])

    # 等待点放在目标后半圆，避免多机同时争抢目标中心。
    base_angle = np.arctan2(forward[1], forward[0]) + np.pi
    slot_offsets = [-0.9, -0.45, 0.45, 0.9, 1.35, -1.35]
    angle = base_angle + slot_offsets[striker_id % len(slot_offsets)]
    slot = target_pos + np.array([np.cos(angle), np.sin(angle)]) * hold_distance
    return np.minimum(np.maximum(slot, BOUNDARY_MIN), BOUNDARY_MAX)


def assign_attack_channels(positions, drone_alive, target_positions, target_alive, groups):
    """为每个目标授权最近的一架打击机进入撞击通道。"""
    candidates_by_target = {t: [] for t in range(N_TARGETS) if target_alive[t]}

    for g in groups:
        target_id = g['target_id']
        if target_id not in candidates_by_target:
            continue
        for sid in g['strike_ids']:
            if sid >= N_DRONES or not drone_alive[sid]:
                continue
            dist = np.linalg.norm(positions[sid] - target_positions[target_id])
            if dist < STRIKE_DETECTION_RANGE:
                candidates_by_target[target_id].append((dist, sid))

    attack_authorized = {}
    waiting_strikers = {}
    for target_id, candidates in candidates_by_target.items():
        if not candidates:
            continue
        candidates.sort(key=lambda item: item[0])
        attack_authorized[target_id] = candidates[0][1]
        waiting_strikers[target_id] = [sid for _, sid in candidates[1:]]

    return attack_authorized, waiting_strikers


def _ollama_generate(payload, timeout=LLM_TIMEOUT_SECONDS):
    data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    request = urllib.request.Request(
        f'{LLM_BASE_URL}/api/generate',
        data=data,
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode('utf-8')
    return json.loads(body)


def _extract_json_object(text):
    if isinstance(text, dict):
        return text
    if not text:
        raise ValueError('empty model response')
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find('{')
        end = stripped.rfind('}')
        if start < 0 or end <= start:
            raise
        return json.loads(stripped[start:end + 1])


def _recover_truncated_llm_response(text):
    if not isinstance(text, str) or not text:
        return None
    reassignments = []
    seen = set()
    pattern = r'"striker"\s*:\s*(-?\d+).*?"from_scout"\s*:\s*(-?\d+).*?"to_scout"\s*:\s*(-?\d+)'
    for match in re.finditer(pattern, text, flags=re.DOTALL):
        item = {
            'striker': int(match.group(1)),
            'from_scout': int(match.group(2)),
            'to_scout': int(match.group(3)),
        }
        key = (item['striker'], item['from_scout'], item['to_scout'])
        if key in seen:
            continue
        seen.add(key)
        reassignments.append(item)
    if not reassignments:
        return None
    reason_match = re.search(r'"reason"\s*:\s*"([^"]*)"', text)
    reason = reason_match.group(1) if reason_match else 'Recovered truncated LLM command'
    return {
        'reason': reason,
        'command': {'reassignments': reassignments},
        'debug': {
            'parse_recovered': True,
            'why_no_move': '',
        },
    }


def _normalize_llm_command(command):
    if not isinstance(command, dict):
        raise ValueError('command is not a JSON object')
    reassignments = command.get('reassignments', [])
    if reassignments is None:
        reassignments = []
    if isinstance(reassignments, str):
        no_op_values = {'', 'none', 'null', 'no', 'no such reassignment', 'no reassignment'}
        if reassignments.strip().lower() in no_op_values:
            reassignments = []
    if not isinstance(reassignments, list):
        raise ValueError('reassignments must be a list')
    normalized = []
    for item in reassignments:
        if not isinstance(item, dict):
            raise ValueError('each reassignment must be an object')
        normalized.append({
            'striker': int(item['striker']),
            'from_scout': int(item['from_scout']),
            'to_scout': int(item['to_scout']),
        })
    return {'reassignments': normalized}


def _ollama_chat(payload, timeout=LLM_TIMEOUT_SECONDS):
    data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    request = urllib.request.Request(
        f'{LLM_BASE_URL}/api/chat',
        data=data,
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode('utf-8'))


def _unwrap_llm_command(obj):
    if isinstance(obj, dict) and 'command' in obj:
        return obj.get('command'), str(obj.get('reason', '')), obj.get('debug', {})
    return obj, '', {}


class ChatHistoryState:
    def __init__(self):
        self.messages = []

    def add_user(self, content):
        self.messages.append({'role': 'user', 'content': content})

    def add_assistant(self, content):
        self.messages.append({'role': 'assistant', 'content': content})

    def snapshot(self):
        return [dict(message) for message in self.messages]


def _chat_payload(messages, num_predict):
    return {
        'model': LLM_MODEL,
        'messages': messages,
        'stream': False,
        'format': 'json',
        'keep_alive': LLM_KEEP_ALIVE,
        'think': False,
        'options': {
            'temperature': 0,
            'num_ctx': LLM_NUM_CTX,
            'num_predict': num_predict,
        },
    }


def build_llm_warmup_message():
    with open(LLM_WARMUP_FILE, 'r', encoding='utf-8') as fp:
        warmup_text = fp.read()
    return (
        warmup_text
        + '\n\nPreload this manual for this simulation chat. Return exactly this JSON only: '
        + '{"reason":"warmup complete","command":{"reassignments":[]},"debug":{"why_no_move":"warmup only"}}'
    )


def build_llm_decision_prompt(state):
    return (
        'Current coordinate-first independent simulation state. Use friendly_uavs '
        'and enemy_targets coordinates to judge reassignment value. The optional '
        'candidate_reassignments list contains legal program-ranked reassignment '
        'candidates; prefer a high-score candidate when it is tactically useful. '
        'Do not assume continuity with other runs. Return JSON only.\n'
        + json.dumps(state, ensure_ascii=False, separators=(',', ':'))
        + '\nHard ownership check: own maps each living striker id string to '
        + 'its current scout group. For every reassignment, look up the '
        + 'striker in own first. The from_scout value must equal that own '
        + 'value, and the striker must also appear inside that donor group ks '
        + 'list. If not, return no such reassignment.\n'
        + 'Important: command.reassignments items may contain only striker, '
        + 'from_scout, and to_scout. Do not copy candidate diagnostic fields '
        + 'such as score, hp, hit, distance, from_target, or to_target into command.\n'
        + 'Output one compact JSON object with keys in this exact order: '
        + '{"reason":"short Chinese explanation first",'
        + '"command":{"reassignments":[]},'
        + '"debug":{"best_receiver":null,"best_donor":null,'
        + '"candidate_striker":null,"why_no_move":"short reason if no move"}}. '
        + 'Do not return bare {"reassignments":[]}. If command.reassignments is empty, '
        + 'reason and debug.why_no_move must explain why no useful legal reassignment exists. '
        + 'If candidate_reassignments is nonempty, seriously consider the first candidate; '
        + 'choose it unless its score or distances still look tactically harmful. If you use '
        + 'candidate_reassignments, copy its striker/from_scout/to_scout exactly. If you reject '
        + 'all candidates, mention the rejected candidate score or distances in why_no_move.'
    )
def call_llm_warmup(chat_history):
    warmup_message = build_llm_warmup_message()
    chat_history.add_user(warmup_message)
    messages_sent = chat_history.snapshot()
    result = _ollama_chat(_chat_payload(messages_sent, LLM_WARMUP_NUM_PREDICT))
    raw_response = (result.get('message') or {}).get('content', '')
    chat_history.add_assistant(raw_response)
    return raw_response, messages_sent


def call_llm_decision(chat_history, state):
    prompt = build_llm_decision_prompt(state)
    chat_history.add_user(prompt)
    messages_sent = chat_history.snapshot()
    raw_response = ''
    result = _ollama_chat(_chat_payload(messages_sent, LLM_DECISION_NUM_PREDICT))
    raw_response = (result.get('message') or {}).get('content', '')
    chat_history.add_assistant(raw_response)
    try:
        try:
            obj = _extract_json_object(raw_response)
        except Exception:
            obj = _recover_truncated_llm_response(raw_response)
            if obj is None:
                raise
        command_obj, reason, debug = _unwrap_llm_command(obj)
        return _normalize_llm_command(command_obj), raw_response, prompt, messages_sent, reason, debug
    except Exception as exc:
        exc.raw_response = raw_response
        exc.prompt = prompt
        exc.chat_messages_sent = messages_sent
        raise
def run_simulation(collect_trajectory=False, seed=None, csv_file=None):
    """运行 M3 团队架构仿真。
    Args:
        collect_trajectory: 收集完整轨迹（可视化用）
        seed: 随机种子
        csv_file: CSV 输出路径（可选），每步写一行
    """
    rng = np.random.default_rng(seed)

    # ===== CSV 输出 =====
    csv_fp = None
    if csv_file:
        csv_fp = open(csv_file, 'w')
        # 表头
        header = ['step', 'time']
        for i in range(N_DRONES):
            t = 'S' if DRONE_TYPE.get(i) == 'scout' else 'K'
            header += [f'{t}{i}_x', f'{t}{i}_y', f'{t}{i}_vx', f'{t}{i}_vy',
                       f'{t}{i}_spd', f'{t}{i}_alive']
        for t in range(N_TARGETS):
            header += [f'T{t}_x', f'T{t}_y', f'T{t}_vx', f'T{t}_vy',
                       f'T{t}_hp', f'T{t}_alive']
        csv_fp.write(','.join(header) + '\n')

    # ===== 初始化无人机 =====
    # 按团队区域初始化位置（侦察机居中，打击机在后方 200m 编队）
    positions = np.zeros((N_DRONES, 2), dtype=np.float64)
    for gi, g in enumerate(GROUPS):
        zone = DRONE_START_ZONES[gi]
        cx = (zone['x'][0] + zone['x'][1]) / 2
        cy = (zone['y'][0] + zone['y'][1]) / 2
        # 侦察机放在区域中心
        positions[g['scout_id']] = [cx, cy]
        # 打击机在侦察机左后方 200m 处排成弧线
        for si, sid in enumerate(g['strike_ids']):
            angle = -np.pi + (si - 1) * np.pi / 2  # 后方 180° 均匀分布，间距 90°
            offset = np.array([np.cos(angle), np.sin(angle)]) * FOLLOW_DISTANCE
            positions[sid] = [cx + offset[0], cy + offset[1]]
    velocities = np.zeros((N_DRONES, 2), dtype=np.float64)
    drone_alive = np.ones(N_DRONES, dtype=bool)
    explosion_queued = np.zeros(N_DRONES, dtype=bool)   # 下一步爆炸
    explosion_range = np.zeros(N_DRONES, dtype=np.float64)  # 爆炸范围

    # ===== 初始化目标 =====
    target_positions = TARGET_START_POSITIONS.copy().astype(np.float64)
    angles = np.deg2rad(np.array(FIXED_TARGET_ANGLES_DEG, dtype=np.float64))
    target_velocities = np.column_stack([
        np.cos(angles) * TARGET_SPEED,
        np.sin(angles) * TARGET_SPEED,
    ]).astype(np.float64)
    target_hp = np.array(TARGET_HP.copy(), dtype=int)
    target_max_hp = target_hp.copy()
    target_alive = np.ones(N_TARGETS, dtype=bool)
    target_death_positions = np.zeros((N_TARGETS, 2), dtype=np.float64)

    # ===== 团队状态（可变副本）=====
    groups = [
        {'scout_id': g['scout_id'],
         'strike_ids': list(g['strike_ids']),
         'target_id': g['target_id']}
        for g in GROUPS
    ]

    # 构建打击机→小组查找表
    striker_group_map = {}
    for gi, g in enumerate(groups):
        for sid in g['strike_ids']:
            striker_group_map[sid] = gi

    # ===== 事件记录 =====
    drone_kill_events = []     # 机间互毁: [(step, i, j, dist), ...]
    impact_events = []         # 撞击事件: [(step, drone_i, target_t, hp_before, hp_after), ...]
    impact_group_events = []   # LLM recent hit history: [(step, scout, striker, target), ...]
    explosion_events = []      # 爆炸事件: [(step, drone_i, range), ...]
    attack_channel_events = [] # 撞击通道事件: [(step, target_id, authorized, waiting), ...]
    pending_llm_commands = []
    llm_command_events = []
    llm_io_records = []
    llm_io_meta = {
        'run_timestamp': _OUTPUT_RUN_STAMP,
        'model': LLM_MODEL,
        'base_url': LLM_BASE_URL,
        'warmup_file': LLM_WARMUP_FILE,
        'keep_alive': LLM_KEEP_ALIVE,
        'num_ctx': LLM_NUM_CTX,
        'decision_num_predict': LLM_DECISION_NUM_PREDICT,
        'command_interval_steps': LLM_COMMAND_INTERVAL,
        'dt': DT,
        'warmup_status': 'not_started',
        'warmup_error': None,
        'warmup_response': '',
        'warmup_messages_sent': [],
        'fixed_apply_delay_seconds': LLM_FIXED_APPLY_DELAY_SECONDS,
        'fixed_apply_delay_steps': LLM_FIXED_APPLY_DELAY_STEPS,
        'target_angles_deg': FIXED_TARGET_ANGLES_DEG,
    }
    attack_authorized = {}
    waiting_strikers = {}
    last_attack_channel_snapshot = {}

    # ===== 轨迹记录 =====
    if collect_trajectory:
        traj = [positions.copy()]
        target_traj = [target_positions.copy()]
        spd_history = [np.linalg.norm(velocities, axis=1)]
        alive_history = [drone_alive.copy()]
        target_alive_history = [target_alive.copy()]
        target_hp_history = [target_hp.copy()]
    else:
        traj = target_traj = spd_history = None
        alive_history = target_alive_history = target_hp_history = None

    # ===== 辅助函数 =====
    def reassign_dead_scouts_strikers():
        """死侦察机的打击机重新分配到最近存活侦察机。"""
        for gi, g in enumerate(groups):
            scout_id = g['scout_id']
            if not drone_alive[scout_id]:
                # 该组的打击机找最近的存活侦察机
                alive_scouts = [gs['scout_id'] for gs in groups if drone_alive[gs['scout_id']]]
                if not alive_scouts:
                    return  # 无存活侦察机，打击机只能靠自己
                for sid in g['strike_ids']:
                    if drone_alive[sid]:
                        dists = [np.linalg.norm(positions[sid] - positions[as_]) for as_ in alive_scouts]
                        new_scout = alive_scouts[np.argmin(dists)]
                        # 找到新侦察机所在的小组
                        for ng, g2 in enumerate(groups):
                            if g2['scout_id'] == new_scout:
                                # 从旧组移除
                                if sid in groups[gi]['strike_ids']:
                                    groups[gi]['strike_ids'].remove(sid)
                                # 加入新组
                                if sid not in groups[ng]['strike_ids']:
                                    groups[ng]['strike_ids'].append(sid)
                                striker_group_map[sid] = ng
                                break

    def reassign_scout_target(scout_gi):
        """侦察机目标被摧毁后，重分配到最近存活目标。"""
        g = groups[scout_gi]
        alive_targets = np.where(target_alive)[0]
        if len(alive_targets) == 0:
            return
        dists = np.linalg.norm(
            positions[g['scout_id']] - target_positions[alive_targets], axis=1)
        g['target_id'] = alive_targets[np.argmin(dists)]

    def find_group_index_by_scout(scout_id):
        for idx, group in enumerate(groups):
            if int(group['scout_id']) == int(scout_id):
                return idx
        return None

    def build_recent_moves():
        moves = []
        for event in llm_command_events:
            if event.get('status') not in ('applied', 'pending'):
                continue
            if event.get('striker') is None:
                continue
            moves.append({
                'step': int(event['call_step']),
                'apply': int(event['apply_step']),
                'k': int(event['striker']),
                'from': int(event['from_scout']),
                'to': int(event['to_scout']),
                'status': event['status'],
            })
        return moves[-LLM_RECENT_MOVE_LIMIT:]

    def count_recent_hits(scout_id, step):
        recent_start = max(1, step - LLM_RECENT_HIT_WINDOW)
        return sum(
            1 for hit_step, hit_scout, _, _ in impact_group_events
            if hit_scout == scout_id and recent_start <= hit_step < step
        )

    def build_candidate_reassignments(step):
        active_groups = []
        for gi, g in enumerate(groups):
            scout_id = int(g['scout_id'])
            target_id = int(g['target_id'])
            if not drone_alive[scout_id] or not target_alive[target_id]:
                continue
            striker_ids = [int(sid) for sid in g['strike_ids'] if drone_alive[sid]]
            active_groups.append({
                'gi': gi,
                's': scout_id,
                't': target_id,
                'hp': int(target_hp[target_id]),
                'hit': int(count_recent_hits(scout_id, step)),
                'ks': striker_ids,
            })

        candidates = []
        for donor in active_groups:
            if not donor['ks']:
                continue
            donor_target_pos = target_positions[donor['t']]
            donor_urgency = donor['hp'] * 100 - donor['hit'] * 45 - len(donor['ks']) * 18
            for receiver in active_groups:
                if receiver['s'] == donor['s'] or receiver['t'] == donor['t']:
                    continue
                receiver_target_pos = target_positions[receiver['t']]
                receiver_scout_pos = positions[receiver['s']]
                receiver_urgency = receiver['hp'] * 100 - receiver['hit'] * 45 - len(receiver['ks']) * 18
                urgency_gain = receiver_urgency - donor_urgency
                for striker in donor['ks']:
                    dist_from_target = float(np.linalg.norm(positions[striker] - donor_target_pos))
                    dist_to_target = float(np.linalg.norm(positions[striker] - receiver_target_pos))
                    dist_to_scout = float(np.linalg.norm(positions[striker] - receiver_scout_pos))
                    distance_gain = dist_from_target - dist_to_target
                    if dist_from_target < 250.0:
                        continue
                    if distance_gain < -300.0:
                        continue
                    score = urgency_gain + 0.12 * distance_gain - 0.015 * dist_to_scout
                    candidates.append({
                        'striker': int(striker),
                        'from_scout': int(donor['s']),
                        'to_scout': int(receiver['s']),
                        'from_target': int(donor['t']),
                        'to_target': int(receiver['t']),
                        'from_hp': int(donor['hp']),
                        'to_hp': int(receiver['hp']),
                        'from_ks': int(len(donor['ks'])),
                        'to_ks': int(len(receiver['ks'])),
                        'from_hit': int(donor['hit']),
                        'to_hit': int(receiver['hit']),
                        'dist_from_target': int(round(dist_from_target)),
                        'dist_to_target': int(round(dist_to_target)),
                        'dist_to_scout': int(round(dist_to_scout)),
                        'distance_gain': int(round(distance_gain)),
                        'score': int(round(score)),
                    })

        candidates.sort(key=lambda item: item['score'], reverse=True)
        return candidates[:LLM_CANDIDATE_REASSIGNMENT_LIMIT]

    def build_llm_state(step):
        state_groups = []
        ownership = {}
        friendly_uavs = []
        enemy_targets = []

        for gi, g in enumerate(groups):
            scout_id = int(g['scout_id'])
            if drone_alive[scout_id] and not target_alive[int(g['target_id'])]:
                reassign_scout_target(gi)

        current_target_by_scout = {
            int(g['scout_id']): int(g['target_id'])
            for g in groups
            if target_alive[int(g['target_id'])]
        }

        for drone_id in range(N_DRONES):
            if not drone_alive[drone_id]:
                continue
            owner_scout = None
            current_target = None
            if DRONE_TYPE.get(drone_id) == 'scout':
                owner_scout = int(drone_id)
                current_target = current_target_by_scout.get(int(drone_id))
            else:
                group_index = striker_group_map.get(drone_id)
                if group_index is None:
                    for gi, g in enumerate(groups):
                        if drone_id in g['strike_ids']:
                            group_index = gi
                            break
                if group_index is not None:
                    owner_scout = int(groups[group_index]['scout_id'])
                    group_target = int(groups[group_index]['target_id'])
                    current_target = group_target if target_alive[group_target] else None
                    ownership[str(int(drone_id))] = owner_scout
            friendly_uavs.append({
                'id': int(drone_id),
                'type': DRONE_TYPE.get(drone_id, 'unknown'),
                'x': int(round(float(positions[drone_id, 0]))),
                'y': int(round(float(positions[drone_id, 1]))),
                'owner_scout': owner_scout,
                'current_target': current_target,
            })

        for target_id in range(N_TARGETS):
            if not target_alive[target_id]:
                continue
            enemy_targets.append({
                'id': int(target_id),
                'x': int(round(float(target_positions[target_id, 0]))),
                'y': int(round(float(target_positions[target_id, 1]))),
                'hp': int(target_hp[target_id]),
            })

        for gi, g in enumerate(groups):
            scout_id = int(g['scout_id'])
            if not drone_alive[scout_id]:
                continue
            target_id = int(g['target_id'])
            if not target_alive[target_id]:
                continue
            recent_hits = count_recent_hits(scout_id, step)
            striker_ids = []
            for sid in g['strike_ids']:
                if not drone_alive[sid]:
                    continue
                striker_ids.append(int(sid))
            state_groups.append({
                's': scout_id,
                't': target_id,
                'hp': int(target_hp[target_id]),
                'ks': striker_ids,
                'hit': int(recent_hits),
            })
        return {
            'step': int(step),
            'friendly_uavs': friendly_uavs,
            'enemy_targets': enemy_targets,
            'own': ownership,
            'groups': state_groups,
            'candidate_reassignments': build_candidate_reassignments(step),
            'recent_moves': build_recent_moves(),
        }

    def queue_llm_decision(step, chat_history):
        state = build_llm_state(step)
        prompt = build_llm_decision_prompt(state)
        if chat_history is None:
            llm_io_records.append({
                'run_timestamp': _OUTPUT_RUN_STAMP,
                'model': LLM_MODEL,
                'call_step': int(step),
                'sim_time_s': float(step * DT),
                'input_state': state,
                'prompt': prompt,
                'raw_response': '',
                'parsed_command': None,
                'elapsed_s': 0.0,
                'delay_steps': None,
                'apply_step': None,
                'status': 'skipped',
                'error': 'no warmup chat history',
                'command_events': [],
                'chat_messages_sent': [],
                'llm_reason': '',
                'llm_debug': {},
            })
            print(f"[LLM-SKIP] Step {step}: no warmup chat history; command skipped")
            return
        print(f"[LLM-CALL] Step {step}: calling {LLM_MODEL}, simulation paused...")
        start = time.perf_counter()
        record = {
            'run_timestamp': _OUTPUT_RUN_STAMP,
            'model': LLM_MODEL,
            'call_step': int(step),
            'sim_time_s': float(step * DT),
            'input_state': state,
            'prompt': prompt,
            'raw_response': '',
            'parsed_command': None,
            'elapsed_s': None,
            'delay_steps': None,
            'apply_step': None,
            'status': 'pending',
            'error': None,
            'command_events': [],
            'chat_messages_sent': [],
            'llm_reason': '',
            'llm_debug': {},
        }
        llm_io_records.append(record)
        record_index = len(llm_io_records) - 1
        try:
            command, raw_response, prompt, messages_sent, reason, debug = call_llm_decision(chat_history, state)
            elapsed = time.perf_counter() - start
        except Exception as exc:
            elapsed = time.perf_counter() - start
            record.update({
                'prompt': getattr(exc, 'prompt', prompt),
                'raw_response': getattr(exc, 'raw_response', ''),
                'chat_messages_sent': getattr(exc, 'chat_messages_sent', []),
                'elapsed_s': float(elapsed),
                'status': 'error',
                'error': str(exc),
            })
            print(f"[LLM-SKIP] Step {step}: LLM failed after {elapsed:.2f}s: {exc}")
            return
        delay_steps = LLM_FIXED_APPLY_DELAY_STEPS
        apply_step = step + delay_steps
        record.update({
            'prompt': prompt,
            'raw_response': raw_response,
            'parsed_command': command,
            'chat_messages_sent': messages_sent,
            'llm_reason': reason,
            'llm_debug': debug,
            'elapsed_s': float(elapsed),
            'delay_steps': int(delay_steps),
            'apply_step': int(apply_step),
        })
        event_indices = []
        for item in command.get('reassignments', []):
            event = {
                'call_step': int(step),
                'apply_step': int(apply_step),
                'delay_steps': int(delay_steps),
                'elapsed': float(elapsed),
                'striker': int(item['striker']),
                'from_scout': int(item['from_scout']),
                'to_scout': int(item['to_scout']),
                'status': 'pending',
                'resolved_step': None,
                'message': '',
                'record_index': record_index,
            }
            llm_command_events.append(event)
            event_indices.append(len(llm_command_events) - 1)
            record['command_events'].append(dict(event))
        if not event_indices:
            record['status'] = 'no_move'
            llm_command_events.append({
                'call_step': int(step),
                'apply_step': int(apply_step),
                'delay_steps': int(delay_steps),
                'elapsed': float(elapsed),
                'striker': None,
                'from_scout': None,
                'to_scout': None,
                'status': 'no_move',
                'resolved_step': int(apply_step),
                'message': 'LLM returned no reassignment',
                'record_index': record_index,
            })
            record['command_events'].append(dict(llm_command_events[-1]))
        pending_llm_commands.append({
            'call_step': int(step),
            'apply_step': int(apply_step),
            'delay_steps': int(delay_steps),
            'elapsed': float(elapsed),
            'command': command,
            'raw_response': raw_response,
            'event_indices': event_indices,
            'record_index': record_index,
        })
        command_text = json.dumps(command, ensure_ascii=False, separators=(',', ':'))
        print(f"[LLM-RETURN] Step {step}: elapsed={elapsed:.2f}s, "
              f"delay_steps={delay_steps}, apply_step={apply_step}, "
              f"command={command_text}")
        if reason:
            print(f"[LLM-REASON] Step {step}: {reason}")
        if debug:
            debug_text = json.dumps(debug, ensure_ascii=False, separators=(',', ':'))
            print(f"[LLM-DEBUG] Step {step}: {debug_text}")

    def sync_llm_io_records():
        for record_index, record in enumerate(llm_io_records):
            if record.get('status') in ('error', 'skipped') and not record.get('command_events'):
                continue
            events = [
                {k: v for k, v in event.items() if k != 'record_index'}
                for event in llm_command_events
                if event.get('record_index') == record_index
            ]
            if not events:
                continue
            record['command_events'] = events
            statuses = {event.get('status') for event in events}
            if statuses == {'no_move'}:
                record['status'] = 'no_move'
            elif 'pending' in statuses:
                record['status'] = 'pending'
            elif statuses == {'applied'}:
                record['status'] = 'applied'
            elif statuses == {'skipped'}:
                record['status'] = 'skipped'
            else:
                record['status'] = 'mixed'

    def apply_pending_llm_commands(step):
        remaining = []
        for pending in pending_llm_commands:
            if pending['apply_step'] > step:
                remaining.append(pending)
                continue
            command = pending['command']
            for cmd_pos, item in enumerate(command.get('reassignments', [])):
                event = None
                if cmd_pos < len(pending.get('event_indices', [])):
                    event = llm_command_events[pending['event_indices'][cmd_pos]]
                striker = int(item.get('striker'))
                from_scout = int(item.get('from_scout'))
                to_scout = int(item.get('to_scout'))
                from_gi = find_group_index_by_scout(from_scout)
                to_gi = find_group_index_by_scout(to_scout)
                if striker < 0 or striker >= N_DRONES or not drone_alive[striker]:
                    if event is not None:
                        event.update(status='skipped', resolved_step=int(step),
                                     message=f'K{striker} not alive')
                    print(f"[LLM-SKIP] Step {step}: striker {striker} is not alive")
                    continue
                if from_gi is None:
                    if event is not None:
                        event.update(status='skipped', resolved_step=int(step),
                                     message=f'S{from_scout} not a group')
                    print(f"[LLM-SKIP] Step {step}: from_scout S{from_scout} is not a group")
                    continue
                if to_gi is None:
                    if event is not None:
                        event.update(status='skipped', resolved_step=int(step),
                                     message=f'S{to_scout} not a group')
                    print(f"[LLM-SKIP] Step {step}: to_scout S{to_scout} is not a group")
                    continue
                if not drone_alive[to_scout]:
                    if event is not None:
                        event.update(status='skipped', resolved_step=int(step),
                                     message=f'S{to_scout} not alive')
                    print(f"[LLM-SKIP] Step {step}: to_scout S{to_scout} is not alive")
                    continue
                if striker not in groups[from_gi]['strike_ids']:
                    if event is not None:
                        event.update(status='skipped', resolved_step=int(step),
                                     message=f'K{striker} no longer in S{from_scout}')
                    print(f"[LLM-SKIP] Step {step}: striker {striker} no longer belongs to S{from_scout}")
                    continue
                if striker in groups[to_gi]['strike_ids']:
                    if event is not None:
                        event.update(status='skipped', resolved_step=int(step),
                                     message=f'K{striker} already in S{to_scout}')
                    print(f"[LLM-SKIP] Step {step}: striker {striker} already belongs to S{to_scout}")
                    continue
                groups[from_gi]['strike_ids'].remove(striker)
                groups[to_gi]['strike_ids'].append(striker)
                striker_group_map[striker] = to_gi
                if event is not None:
                    event.update(status='applied', resolved_step=int(step),
                                 message=f'K{striker} moved S{from_scout}->S{to_scout}')
                print(f"[LLM-APPLY] Step {step}: K{striker} moved from S{from_scout} to S{to_scout}")
        pending_llm_commands[:] = remaining
        sync_llm_io_records()

    print(f"[LLM-WARMUP] calling {LLM_MODEL} with commander manual via chat history...")
    chat_history = ChatHistoryState()
    try:
        raw_warmup_response, warmup_messages_sent = call_llm_warmup(chat_history)
        llm_io_meta['warmup_status'] = 'ready'
        llm_io_meta['warmup_response'] = raw_warmup_response
        llm_io_meta['warmup_messages_sent'] = warmup_messages_sent
        print("[LLM-WARMUP] chat history ready")
    except Exception as exc:
        chat_history = None
        llm_io_meta['warmup_status'] = 'error'
        llm_io_meta['warmup_error'] = str(exc)
        print(f"[LLM-WARMUP] failed: {exc}")

    # ===== 控制台输出 =====
    print("=" * 70)
    print("  里程碑3（M3）：团队架构 — 侦察机 + 打击机")
    print("=" * 70)
    print(f"  小组数量       : {len(groups)} 组 (每组 1侦察+3打击)")
    print(f"  目标数量       : {N_TARGETS}")
    print(f"  PD 控制        : Kp={KP}, Kd={KD}")
    print(f"  斥力           : 增益={REPULSIVE_GAIN}, 半径={REPULSIVE_RADIUS}m")
    print(f"  侦察机速度     : {SCOUT_SPEED_AIR}/{SCOUT_SPEED_WATER} m/s (空中/水下)")
    print(f"  打击机速度     : {STRIKER_SPEED_AIR}/{STRIKER_SPEED_WATER} m/s (空中/水下)")
    print(f"  打击机探测     : {STRIKE_DETECTION_RANGE}m")
    print(f"  目标速度       : {TARGET_SPEED} m/s")
    print(f"  爆炸范围       : 打击机{STRIKER_EXPLOSION_RANGE}m, 侦察机{SCOUT_EXPLOSION_RANGE}m")
    print("-" * 70)
    print("  小组配置:")
    for g in groups:
        print(f"    G{g['scout_id']//4}: 侦察机={g['scout_id']}, "
              f"打击机={g['strike_ids']}, 目标=T{g['target_id']}")
    print("-" * 70)

    # ===== 主循环 =====
    for step in range(1, MAX_STEPS + 1):

        apply_pending_llm_commands(step)
        if step == 1 or (step - 1) % LLM_COMMAND_INTERVAL == 0:
            queue_llm_decision(step, chat_history)

        # ---- 0. 目标移动 + 边界反弹 ----
        target_positions += target_velocities * DT
        for dim in (0, 1):
            low = target_positions[:, dim] < BOUNDARY_MIN[dim]
            high = target_positions[:, dim] > BOUNDARY_MAX[dim]
            target_velocities[low, dim] *= -1.0
            target_velocities[high, dim] *= -1.0
            target_positions[low, dim] = BOUNDARY_MIN[dim]
            target_positions[high, dim] = BOUNDARY_MAX[dim]

        # ---- 0.5 处理上一步排队中的爆炸（延迟1步）----
        new_queue = np.zeros(N_DRONES, dtype=bool)
        new_range = np.zeros(N_DRONES, dtype=np.float64)
        for i in range(N_DRONES):
            if explosion_queued[i] and drone_alive[i]:
                drone_alive[i] = False
                velocities[i] = 0.0
                exp_r = explosion_range[i]
                explosion_events.append((step, i, exp_r))
                print(f"  💥 爆炸 !! Step {step:5d}: "
                      f"无人机 {i:2d} ({DRONE_TYPE[i]}) 爆炸, 范围={exp_r:.0f}m")
                # 摧毁范围内的无人机
                for j in range(N_DRONES):
                    if j != i and drone_alive[j]:
                        d = np.linalg.norm(positions[i] - positions[j])
                        if d < exp_r:
                            if DRONE_TYPE[j] == 'striker':
                                # 打击机在爆炸范围内 → 排队下步爆炸
                                if not explosion_queued[j]:
                                    new_queue[j] = True
                                    new_range[j] = STRIKER_EXPLOSION_RANGE
                                    print(f"    → 打击机 {j} 被卷入, 下一步爆炸")
                            else:
                                # 侦察机在爆炸范围内
                                new_queue[j] = True
                                new_range[j] = SCOUT_EXPLOSION_RANGE
                                print(f"    → 侦察机 {j} 被卷入, 下一步爆炸(30m)")
                # 范围内目标扣 1 HP
                for t in range(N_TARGETS):
                    if target_alive[t]:
                        d = np.linalg.norm(positions[i] - target_positions[t])
                        if d < exp_r:
                            target_hp[t] -= 1
                            print(f"    → 目标 T{t} HP-1 (爆炸波及), HP={max(0,target_hp[t])}")
                            if target_hp[t] <= 0:
                                target_alive[t] = False
                                target_hp[t] = 0
                                target_death_positions[t] = target_positions[t].copy()
                                print(f"  >>> 目标 T{t} 已被摧毁！<<<")
        explosion_queued = new_queue
        explosion_range = new_range

        # ---- 0.6 侦察机互毁已禁用 ----

        # ---- 0.7 侦察机：靠近目标后 200m 盘旋 ----
        SCOUT_ORBIT_DISTANCE = 150.0  # 侦察机盘旋距离
        for gi, g in enumerate(groups):
            scout_id = g['scout_id']
            if not drone_alive[scout_id]:
                continue
            t = g['target_id']
            if not target_alive[t]:
                reassign_scout_target(gi)
                t = g['target_id']
                if not target_alive[t]:
                    continue
            dist_to_target = np.linalg.norm(positions[scout_id] - target_positions[t])
            if dist_to_target < SCOUT_ORBIT_DISTANCE:
                att = compute_attraction_pd(positions[scout_id], velocities[scout_id],
                                            target_positions[t], target_velocities[t],
                                            KP * 0.15, KD)
                to_target = positions[scout_id] - target_positions[t]
                d = np.linalg.norm(to_target)
                if d > 1e-6:
                    rep_from_target = 3.0 * (1.0 / d - 1.0 / SCOUT_ORBIT_DISTANCE) * (to_target / d)
                else:
                    rep_from_target = np.zeros(2)
                rep = compute_repulsion(positions[scout_id], positions[drone_alive],
                                         REPULSIVE_GAIN, REPULSIVE_RADIUS)
                acc = att + rep + rep_from_target
            else:
                att = compute_attraction_pd(positions[scout_id], velocities[scout_id],
                                            target_positions[t], target_velocities[t], KP, KD)
                rep = compute_repulsion(positions[scout_id], positions[drone_alive],
                                         REPULSIVE_GAIN, REPULSIVE_RADIUS)
                acc = att + rep
            max_spd = get_max_speed(scout_id, positions[scout_id, 1])
            positions[scout_id], velocities[scout_id] = update_motion(
                positions[scout_id], velocities[scout_id], acc, DT, max_spd)

            # 侦察机不攻击，只盘旋引导

            # 侦察机 vs 打击机互毁已禁用

        # ---- 0.8 攻击通道授权 ----
        attack_authorized, waiting_strikers = assign_attack_channels(
            positions, drone_alive, target_positions, target_alive, groups)
        current_attack_channel_snapshot = {}
        for target_id, authorized in sorted(attack_authorized.items()):
            waiting = waiting_strikers.get(target_id, [])
            current_attack_channel_snapshot[target_id] = (authorized, tuple(waiting))
            if waiting:
                previous = last_attack_channel_snapshot.get(target_id)
                if previous != current_attack_channel_snapshot[target_id]:
                    attack_channel_events.append((step, target_id, authorized, waiting.copy()))
                    print(f"  [ATTACK-CHANNEL] Step {step:5d}: T{target_id} 授权 K{authorized} 进入撞击通道, "
                          f"等待={waiting}")
        last_attack_channel_snapshot = current_attack_channel_snapshot

        # ---- 0.9 打击机行为 ----
        for gi, g in enumerate(groups):
            for sid in list(g['strike_ids']):  # 列表可能动态变化
                if sid >= N_DRONES or not drone_alive[sid]:
                    continue
                target_id = g['target_id']
                scout_id = g['scout_id']
                dist_to_target = (np.linalg.norm(positions[sid] - target_positions[target_id])
                                  if target_alive[target_id] else 1e9)
                authorized_sid = attack_authorized.get(target_id)

                # 优先级1: 攻击通道控制。授权机进入终端撞击，其他机在外侧等待。
                if target_alive[target_id] and dist_to_target < STRIKE_DETECTION_RANGE:
                    if sid == authorized_sid:
                        kp_scale = TERMINAL_ATTRACTION_SCALE if dist_to_target < TERMINAL_ATTACK_RANGE else 1.0
                        rep_scale = TERMINAL_REPULSION_SCALE if dist_to_target < TERMINAL_ATTACK_RANGE else 1.0
                        att = compute_attraction_pd(positions[sid], velocities[sid],
                                                    target_positions[target_id],
                                                    target_velocities[target_id],
                                                    KP * kp_scale, KD)
                        rep = compute_repulsion(positions[sid], positions[drone_alive],
                                                 REPULSIVE_GAIN * rep_scale, REPULSIVE_RADIUS)
                        acc = att + rep
                    else:
                        wait_pt = _compute_wait_slot(target_positions[target_id],
                                                     target_velocities[target_id],
                                                     sid, ATTACK_HOLD_DISTANCE)
                        att = compute_attraction_pd(positions[sid], velocities[sid],
                                                    wait_pt, target_velocities[target_id],
                                                    KP * 0.55, KD)
                        rep = compute_repulsion(positions[sid], positions[drone_alive],
                                                 REPULSIVE_GAIN, REPULSIVE_RADIUS)
                        acc = att + rep

                # 优先级2: 跟随侦察机
                elif drone_alive[scout_id]:
                    follow_pt = _compute_follow_target(
                        positions[scout_id], velocities[scout_id], FOLLOW_DISTANCE, sid)
                    att = compute_attraction_pd(positions[sid], velocities[sid],
                                                follow_pt, velocities[scout_id], KP * 0.6, KD)
                    rep = compute_repulsion(positions[sid], positions[drone_alive],
                                             REPULSIVE_GAIN, REPULSIVE_RADIUS)
                    acc = att + rep

                # 优先级3: 侦察机死了 — 已经由 reassign 处理
                else:
                    continue

                max_spd = get_max_speed(sid, positions[sid, 1])
                positions[sid], velocities[sid] = update_motion(
                    positions[sid], velocities[sid], acc, DT, max_spd)

                # 撞击目标检测
                if (target_alive[target_id] and sid == authorized_sid and
                        dist_to_target < COLLISION_DISTANCE):
                    hp_before = target_hp[target_id]
                    target_hp[target_id] -= 1
                    hp_after = target_hp[target_id]
                    drone_alive[sid] = False
                    velocities[sid] = 0.0
                    explosion_queued[sid] = True
                    explosion_range[sid] = STRIKER_EXPLOSION_RANGE
                    impact_events.append((step, sid, target_id, hp_before, hp_after))
                    impact_group_events.append((step, scout_id, sid, target_id))
                    print(f"  ** 撞击 ** Step {step:5d}: "
                          f"打击机 {sid:2d} → 目标 T{target_id}  "
                          f"HP: {hp_before} → {max(0, hp_after)}  距离={dist_to_target:.2f}m")
                    if target_hp[target_id] <= 0:
                        target_alive[target_id] = False
                        target_hp[target_id] = 0
                        target_death_positions[target_id] = target_positions[target_id].copy()
                        print(f"  >>> 目标 T{target_id} 已被摧毁！<<<")
                        reassign_scout_target(gi)
                    continue

                # 打击机 vs 侦察机互毁已禁用

        # ---- 0.9 无人机互毁已禁用 ----

        # ---- 1. 边界约束 ----
        for dim in (0, 1):
            low = positions[:, dim] < BOUNDARY_MIN[dim]
            high = positions[:, dim] > BOUNDARY_MAX[dim]
            positions[low, dim] = BOUNDARY_MIN[dim]
            positions[high, dim] = BOUNDARY_MAX[dim]
            velocities[low | high, dim] = 0.0

        # ---- 2. 胜负判定 ----
        alive_target_count = np.sum(target_alive)
        alive_strikers = np.sum([drone_alive[sid] for sid in STRIKER_IDS])

        if alive_target_count == 0:
            alive_d = np.sum(drone_alive)
            print("-" * 70)
            print(f"  ★★★ 胜利！所有目标已被摧毁！ ★★★")
            print(f"      步数: {step}  存活无人机: {alive_d}/{N_DRONES}")
            print("=" * 70)
            if csv_fp: csv_fp.close()
            return _build_result(True, 'win', step, positions, velocities,
                                 drone_alive, target_alive, target_hp, target_max_hp,
                                 target_positions, target_velocities,
                                 drone_kill_events, impact_events, explosion_events,
                                 traj, target_traj, spd_history,
                                 alive_history, target_alive_history,
                                 target_hp_history, collect_trajectory,
                                 llm_command_events, llm_io_records, llm_io_meta)

        if alive_strikers == 0:
            alive_t = np.sum(target_alive)
            print("-" * 70)
            print(f"  XXX 失败！所有打击机已被摧毁！ XXX")
            print(f"      步数: {step}  存活目标: {alive_t}/{N_TARGETS}")
            print("=" * 70)
            return _build_result(False, 'lose', step, positions, velocities,
                                 drone_alive, target_alive, target_hp, target_max_hp,
                                 target_positions, target_velocities,
                                 drone_kill_events, impact_events, explosion_events,
                                 traj, target_traj, spd_history,
                                 alive_history, target_alive_history,
                                 target_hp_history, collect_trajectory,
                                 llm_command_events, llm_io_records, llm_io_meta)

        # ---- 3. 轨迹记录 ----
        if collect_trajectory:
            frozen = target_positions.copy()
            for t in range(N_TARGETS):
                if not target_alive[t]:
                    frozen[t] = target_death_positions[t]
            traj.append(positions.copy())
            target_traj.append(frozen)
            spd_history.append(np.linalg.norm(velocities, axis=1))
            alive_history.append(drone_alive.copy())
            target_alive_history.append(target_alive.copy())
            target_hp_history.append(target_hp.copy())

        # ---- 3.5 CSV 输出 ----
        if csv_fp:
            spd = np.linalg.norm(velocities, axis=1)
            row = [str(step), f'{step*DT:.2f}']
            for i in range(N_DRONES):
                row += [f'{positions[i,0]:.2f}', f'{positions[i,1]:.2f}',
                        f'{velocities[i,0]:.2f}', f'{velocities[i,1]:.2f}',
                        f'{spd[i]:.2f}', str(int(drone_alive[i]))]
            for t in range(N_TARGETS):
                row += [f'{target_positions[t,0]:.2f}', f'{target_positions[t,1]:.2f}',
                        f'{target_velocities[t,0]:.2f}', f'{target_velocities[t,1]:.2f}',
                        str(target_hp[t]), str(int(target_alive[t]))]
            csv_fp.write(','.join(row) + '\n')
            if step % 500 == 0:
                csv_fp.flush()

        # ---- 4. 日志 ----
        if step % LOG_INTERVAL == 0:
            alive_d = np.sum(drone_alive)
            alive_t = np.sum(target_alive)
            speeds = np.linalg.norm(velocities, axis=1)
            active_spd = speeds[drone_alive] if np.any(drone_alive) else [0]
            print(f"  Step {step:5d} | "
                  f"存活: {alive_d}/{N_DRONES} | "
                  f"目标: {alive_t}/{N_TARGETS} | "
                  f"均速: {np.mean(active_spd):5.1f} m/s | "
                  f"HP: {target_hp.tolist()}")

    # ---- 超时 ----
    alive_d = np.sum(drone_alive)
    alive_t = np.sum(target_alive)
    print("-" * 70)
    print(f"  [超时] 达到最大步数 {MAX_STEPS}，平局！")
    print(f"         存活无人机: {alive_d}/{N_DRONES}")
    print(f"         存活目标: {alive_t}/{N_TARGETS}")
    print("=" * 70)
    if csv_fp: csv_fp.close()
    return _build_result(False, 'timeout', MAX_STEPS, positions, velocities,
                         drone_alive, target_alive, target_hp, target_max_hp,
                         target_positions, target_velocities,
                         drone_kill_events, impact_events, explosion_events,
                         traj, target_traj, spd_history,
                         alive_history, target_alive_history,
                         target_hp_history, collect_trajectory,
                         llm_command_events, llm_io_records, llm_io_meta)


def _build_result(arrived, outcome, steps, positions, velocities,
                  drone_alive, target_alive,
                  target_hp, target_max_hp,
                  target_positions, target_velocities,
                  drone_kill_events, impact_events, explosion_events,
                  traj, target_traj, spd_history,
                  alive_history, target_alive_history,
                  target_hp_history, collect_trajectory,
                  llm_command_events=None,
                  llm_io_records=None,
                  llm_io_meta=None):
    """构建返回结果 dict（团队架构版）。"""
    result = {
        'arrived': arrived,
        'outcome': outcome,
        'steps': steps,
        'final_positions': positions,
        'final_velocities': velocities,
        'drone_alive': drone_alive,
        'target_alive': target_alive,
        'target_hp': target_hp,
        'target_max_hp': target_max_hp,
        'target_positions': target_positions,
        'target_velocities': target_velocities,
        'drone_kill_events': drone_kill_events,
        'impact_events': impact_events,
        'explosion_events': explosion_events,
        'llm_command_events': llm_command_events or [],
        'llm_io_records': llm_io_records or [],
        'llm_io_meta': llm_io_meta or {},
    }
    if collect_trajectory:
        result['trajectory'] = np.array(traj)
        result['target_trajectory'] = np.array(target_traj)
        result['speed_history'] = np.array(spd_history)
        result['alive_history'] = np.array(alive_history)
        result['target_alive_history'] = np.array(target_alive_history)
        result['target_hp_history'] = np.array(target_hp_history)
    return result


# ==============================================================================
# 实时可视化
# ==============================================================================

def _json_ready(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    return value


def _strip_internal_event_fields(record):
    cleaned = dict(record)
    cleaned['command_events'] = [
        {k: v for k, v in event.items() if k != 'record_index'}
        for event in cleaned.get('command_events', [])
    ]
    return _json_ready(cleaned)


def _strip_warmup_for_markdown(messages):
    visible = []
    for idx, message in enumerate(messages or []):
        item = dict(message)
        if idx == 0 and item.get('role') == 'user':
            item['content'] = '[warmup manual omitted in Markdown; the real request includes it]'
        visible.append(item)
    return visible


def export_llm_io_logs(result, md_file):
    records = [_strip_internal_event_fields(r)
               for r in result.get('llm_io_records', [])]
    meta = _json_ready(result.get('llm_io_meta', {}))
    if meta.get('outcome') is None:
        meta['outcome'] = _json_ready(result.get('outcome'))
    if meta.get('steps') is None:
        meta['steps'] = _json_ready(result.get('steps'))
    records = _json_ready(records)
    os.makedirs(os.path.dirname(md_file), exist_ok=True)
    with open(md_file, 'w', encoding='utf-8') as fp:
        fp.write('# Ollama Manual Chat \u5bf9\u7167\u6587\u6863\n\n')
        fp.write('## Run Summary\n\n')
        fp.write(f"- Model: `{meta.get('model', LLM_MODEL)}`\n")
        fp.write(f"- Run timestamp: `{meta.get('run_timestamp', _OUTPUT_RUN_STAMP)}`\n")
        fp.write(f"- Outcome: `{meta.get('outcome')}`\n")
        fp.write(f"- Total steps: `{meta.get('steps')}`\n")
        fp.write(f"- Warmup status: `{meta.get('warmup_status')}`\n")
        fp.write(f"- Warmup file: `{meta.get('warmup_file')}`\n")
        fp.write(f"- Fixed target angles deg: `{meta.get('target_angles_deg')}`\n")
        fp.write(f"- Fixed apply delay: `{meta.get('fixed_apply_delay_seconds')}` s / `{meta.get('fixed_apply_delay_steps')}` steps\n")
        if meta.get('warmup_error'):
            fp.write(f"- Warmup error: `{meta.get('warmup_error')}`\n")
        fp.write('\n')

        fp.write('## Warmup\n\n')
        fp.write('Warmup is sent as the first real chat-history message. The long warmup user message is omitted here for readability.\n\n')
        fp.write('### Warmup Response\n\n')
        fp.write('```text\n')
        fp.write(str(meta.get('warmup_response') or ''))
        fp.write('\n```\n\n')

        if not records:
            fp.write('No LLM calls were recorded.\n')
        for idx, record in enumerate(records, start=1):
            fp.write(f"## Call {idx}: Step {record.get('call_step')} -> Apply Step {record.get('apply_step')}\n\n")
            fp.write(f"- Status: `{record.get('status')}`\n")
            fp.write(f"- Sim time: `{record.get('sim_time_s')}` s\n")
            fp.write(f"- Elapsed: `{record.get('elapsed_s')}` s\n")
            fp.write(f"- Delay steps: `{record.get('delay_steps')}`\n")
            if record.get('llm_reason'):
                fp.write(f"- Reason: {record.get('llm_reason')}\n")
            if record.get('llm_debug'):
                fp.write(f"- Debug: `{json.dumps(record.get('llm_debug'), ensure_ascii=False, separators=(',', ':'))}`\n")
            if record.get('error'):
                fp.write(f"- Error: `{record.get('error')}`\n")
            fp.write('\n')

            fp.write('### Input State\n\n')
            fp.write('```json\n')
            fp.write(json.dumps(record.get('input_state'), ensure_ascii=False, indent=2))
            fp.write('\n```\n\n')

            fp.write('### Chat Messages Sent To LLM\n\n')
            fp.write('Warmup is included in the real request but its long content is omitted below.\n\n')
            fp.write('```json\n')
            fp.write(json.dumps(_strip_warmup_for_markdown(record.get('chat_messages_sent')), ensure_ascii=False, indent=2))
            fp.write('\n```\n\n')

            fp.write('### Raw Response\n\n')
            fp.write('```text\n')
            fp.write(str(record.get('raw_response') or ''))
            fp.write('\n```\n\n')

            fp.write('### Parsed Command\n\n')
            fp.write('```json\n')
            fp.write(json.dumps(record.get('parsed_command'), ensure_ascii=False, indent=2))
            fp.write('\n```\n\n')

            fp.write('### Execution Result\n\n')
            events = record.get('command_events') or []
            if not events:
                fp.write('- No command event.\n\n')
            else:
                for event in events:
                    striker = event.get('striker')
                    from_scout = event.get('from_scout')
                    to_scout = event.get('to_scout')
                    if striker is None:
                        fp.write(f"- `{event.get('status')}`: {event.get('message')}\n")
                    else:
                        fp.write(
                            f"- `{event.get('status')}`: K{striker} "
                            f"S{from_scout}->S{to_scout}; "
                            f"resolved_step={event.get('resolved_step')}; "
                            f"{event.get('message')}\n"
                        )
                fp.write('\n')

    print(f"  LLM I/O Markdown: {md_file}")
def _draw_llm_command_panel(ax_panel, idx, events, max_rows=6):
    from matplotlib.patches import Circle, FancyArrowPatch

    ax_panel.clear()
    ax_panel.set_xlim(0, 1)
    ax_panel.set_ylim(0, 1)
    ax_panel.axis('off')
    ax_panel.text(0.04, 0.965, 'LLM COMMANDS', fontsize=14,
                  fontweight='bold', ha='left', va='top')
    ax_panel.text(0.04, 0.925, f'Step {idx}', fontsize=9,
                  color='#666666', ha='left', va='top')

    visible = [e for e in events if int(e.get('call_step', 10**12)) <= idx]
    visible = visible[-max_rows:]
    if not visible:
        ax_panel.text(0.5, 0.52, 'No LLM command yet', fontsize=11,
                      color='#777777', ha='center', va='center')
        return

    def draw_badge(x, y, label, color, radius=0.045):
        circ = Circle((x, y), radius, facecolor=color, edgecolor='white',
                      linewidth=1.6, zorder=3)
        ax_panel.add_patch(circ)
        ax_panel.text(x, y, label, color='white', fontsize=9,
                      fontweight='bold', ha='center', va='center', zorder=4)

    row_h = 0.15
    y0 = 0.82
    for row, event in enumerate(visible):
        y = y0 - row * row_h
        status = event.get('status', 'pending')
        if idx < int(event.get('apply_step', 0)) and status == 'pending':
            status_text = 'PENDING'
            status_color = '#f39c12'
        elif status == 'applied':
            status_text = 'APPLIED'
            status_color = '#2ecc71'
        elif status == 'skipped':
            status_text = 'SKIPPED'
            status_color = '#e74c3c'
        elif status == 'no_move':
            status_text = 'NO MOVE'
            status_color = '#777777'
        else:
            status_text = status.upper()
            status_color = '#777777'

        ax_panel.text(0.04, y + 0.038,
                      f"call {event.get('call_step')} -> apply {event.get('apply_step')}",
                      fontsize=7.5, color='#666666', ha='left', va='center')
        ax_panel.text(0.96, y + 0.038, status_text, fontsize=7.5,
                      color=status_color, fontweight='bold',
                      ha='right', va='center')

        if event.get('striker') is None:
            ax_panel.text(0.06, y - 0.012, event.get('message', 'No reassignment'),
                          fontsize=9, color='#555555', ha='left', va='center')
            continue

        striker = int(event['striker'])
        from_scout = int(event['from_scout'])
        to_scout = int(event['to_scout'])
        from_color = DRONE_COLOR.get(from_scout, '#999999')
        striker_color = DRONE_COLOR.get(striker, '#999999')
        to_color = DRONE_COLOR.get(to_scout, '#999999')

        draw_badge(0.17, y - 0.015, f'S{from_scout}', from_color, radius=0.043)
        draw_badge(0.43, y - 0.015, f'K{striker}', striker_color, radius=0.047)
        arrow = FancyArrowPatch((0.50, y - 0.015), (0.72, y - 0.015),
                                arrowstyle='-|>', mutation_scale=14,
                                linewidth=1.8, color=status_color, zorder=2)
        ax_panel.add_patch(arrow)
        draw_badge(0.80, y - 0.015, f'S{to_scout}', to_color, radius=0.043)

        message = event.get('message') or f"K{striker} S{from_scout}->S{to_scout}"
        ax_panel.text(0.04, y - 0.064, message, fontsize=7.5,
                      color='#555555', ha='left', va='center')


def plot_simulation_realtime(result):
    """M3 实时动画 — 目标分色+HP数字，无人机编号圆圈+目标色填充。"""
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation

    traj = result['trajectory']
    target_traj = result['target_trajectory']
    alive_hist = result['alive_history']
    target_alive_hist = result['target_alive_history']
    hp_hist = result['target_hp_history']
    assign_hist = None  # 团队架构版不需要 assignments_history
    spd_history = result.get('speed_history')         # (steps, N_DRONES)
    drone_collisions = result.get('drone_collisions', [])
    drone_kill_events = result.get('drone_kill_events', [])
    impact_events = result.get('impact_events', [])
    target_max_hp = result['target_max_hp']

    total_frames = len(traj)

    # 目标固定颜色（6 种区分度高的颜色）
    TARGET_COLORS = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
    #               红         蓝         绿         橙         紫         青

    # 撞击查找表
    impact_by_step = {}
    for (step, i, t, _, _) in impact_events:
        impact_by_step.setdefault(step, []).append((i, t))

    # ---- 图形 ----
    fig = plt.figure(figsize=(22, 10))
    fig.suptitle("Milestone 3 — UAV Strike Game: Pursue, Impact, Destroy",
                 fontsize=15, fontweight='bold')

    # --- 左图：俯视图 ---
    ax_traj = fig.add_subplot(1, 2, 1)
    ax_traj.set_xlabel("X (m)")
    ax_traj.set_ylabel("Y (m)")
    ax_traj.set_title("2D Battlefield — Coloured by Target Assignment")
    ax_traj.set_aspect('equal')
    ax_traj.grid(True, alpha=0.3)
    ax_traj.set_xlim(BOUNDARY_MIN[0] - 50, BOUNDARY_MAX[0] + 50)
    ax_traj.set_ylim(BOUNDARY_MIN[1] - 50, BOUNDARY_MAX[1] + 50)

    # 介质分界线
    ax_traj.axhline(y=MEDIUM_BOUNDARY, color='cyan', linestyle='--', linewidth=1.5,
                    alpha=0.5, label=f'Water Line (Y={MEDIUM_BOUNDARY:.0f})')
    ax_traj.text(BOUNDARY_MAX[0] - 30, MEDIUM_BOUNDARY + 15, 'AIR',
                 fontsize=9, color='deepskyblue', ha='right', alpha=0.7)
    ax_traj.text(BOUNDARY_MAX[0] - 30, MEDIUM_BOUNDARY - 15, 'WATER',
                 fontsize=9, color='blue', ha='right', alpha=0.7)

    # ---- 目标元素 ----
    target_stars = []       # 星形图标
    target_hp_labels = []   # HP 数字标签
    target_traj_lines = []  # 移动轨迹（虚线）
    for t in range(N_TARGETS):
        c = TARGET_COLORS[t]
        # 轨迹
        (tl,) = ax_traj.plot([], [], '--', linewidth=1.2, alpha=0.4, color=c)
        target_traj_lines.append(tl)
        # 星形
        (s,) = ax_traj.plot([], [], '*', markersize=20, color=c,
                           markeredgecolor='black', markeredgewidth=0.8, zorder=10)
        target_stars.append(s)
        # HP 标签（小圆底白字）
        hp_lbl = ax_traj.text(0, 0, '', ha='center', va='center',
                              fontsize=8, fontweight='bold', color='white', zorder=12,
                              bbox=dict(boxstyle='circle,pad=0.15',
                                        facecolor=c, edgecolor='white', linewidth=0.8))
        hp_lbl.set_visible(False)
        target_hp_labels.append(hp_lbl)

    # ---- 无人机元素 ----
    drone_traj_lines = []   # 轨迹线
    drone_icons = []        # 编号圆圈（目标色填充）
    drone_labels = []       # 编号文字（白字覆盖）
    for i in range(N_DRONES):
        # 轨迹（浅灰）
        (tl,) = ax_traj.plot([], [], '-', linewidth=0.6, alpha=0.35, color='gray')
        drone_traj_lines.append(tl)
        # 大圆（填充色 = 目标色）
        (dot,) = ax_traj.plot([], [], 'o', markersize=11, color='gray',
                              markeredgecolor='white', markeredgewidth=0.5, zorder=8)
        drone_icons.append(dot)
        # 编号文字
        lbl = ax_traj.text(0, 0, str(i + 1), ha='center', va='center',
                           fontsize=6, fontweight='bold', color='white', zorder=9)
        lbl.set_visible(False)
        drone_labels.append(lbl)

    # 速度面板（左图左下角，与左上角信息框同风格，底层不遮挡）
    speed_panel = ax_traj.text(0.02, 0.02, '', transform=ax_traj.transAxes,
                               fontsize=8.5, verticalalignment='bottom',
                               fontfamily='monospace', zorder=0,
                               bbox=dict(boxstyle='round,pad=0.5',
                                         facecolor='white', edgecolor='#cccccc',
                                         alpha=0.88))

    # 碰撞红圈 + 撞击闪光
    collision_rings = []
    impact_rings = []
    for i in range(N_DRONES):
        (cr,) = ax_traj.plot([], [], 'o', markersize=22, markerfacecolor='none',
                             markeredgecolor='red', markeredgewidth=3.5,
                             zorder=13, alpha=0.9)
        cr.set_visible(False); collision_rings.append(cr)
        (ir,) = ax_traj.plot([], [], 'o', markersize=32, markerfacecolor='none',
                             markeredgecolor='yellow', markeredgewidth=4.0,
                             zorder=14, alpha=0.95)
        ir.set_visible(False); impact_rings.append(ir)

    # 爆炸范围圆圈（透明）
    TARGET_COLORS_LOCAL = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
    explosion_circles = []
    for i in range(N_DRONES):
        exp_r = SCOUT_EXPLOSION_RANGE if DRONE_TYPE.get(i) == 'scout' else STRIKER_EXPLOSION_RANGE
        ms = exp_r * 2 * 1.3  # 近似换算 markersize（points）
        (ec,) = ax_traj.plot([], [], 'o', markersize=ms, markerfacecolor='gray',
                             markeredgecolor='gray', markeredgewidth=1.0,
                             zorder=5, alpha=EXPLOSION_CIRCLE_ALPHA)
        ec.set_visible(False)
        explosion_circles.append(ec)

    # 侦察机跟随范围虚线圆（200m 灰黑色）
    from matplotlib.patches import Circle
    follow_circles = []
    for i in range(N_DRONES):
        if DRONE_TYPE.get(i) == 'scout':
            fc = Circle((0, 0), FOLLOW_DISTANCE, fill=False, linestyle='--',
                       edgecolor='#444444', linewidth=1.8, alpha=FOLLOW_CIRCLE_ALPHA, zorder=4)
            fc.set_visible(False)
            ax_traj.add_patch(fc)
            follow_circles.append(fc)
        else:
            follow_circles.append(None)

    # 起始位置
    ax_traj.scatter(traj[0, :, 0], traj[0, :, 1],
                    marker='o', s=15, c='black', alpha=0.3, zorder=3, label='Start')

    # 图例：目标颜色
    from matplotlib.lines import Line2D
    legend_items = []
    for t in range(N_TARGETS):
        legend_items.append(Line2D([0], [0], marker='*', color='w',
                                   markerfacecolor=TARGET_COLORS[t],
                                   markersize=12, label=f'T{t}'))
    ax_traj.legend(handles=legend_items, loc='lower right', fontsize=7, ncol=3,
                   title='Targets', title_fontsize=8)

    info_text = ax_traj.text(0.02, 0.98, '', transform=ax_traj.transAxes,
                             fontsize=7.5, verticalalignment='top',
                             fontfamily='monospace',
                             bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))

    # --- 右图 ---
    ax_right = fig.add_subplot(1, 2, 2)
    ax_right.set_xlabel("Time (s)")
    ax_right.set_ylabel("Count", color='tab:blue')
    ax_right.set_title("Alive Units & Target HP")
    ax_right.grid(True, alpha=0.3)
    ax_right.set_ylim(-0.5, N_DRONES + 1)

    (alive_drones_line,) = ax_right.plot([], [], color='tab:blue', linewidth=2.0,
                                         label='Alive Drones')
    (alive_targets_line,) = ax_right.plot([], [], color='tab:red', linewidth=2.0,
                                          label='Alive Targets')

    ax_impact = ax_right.twinx()
    ax_impact.set_ylabel("Impacts", color='tab:orange')
    (impact_count_line,) = ax_impact.plot([], [], color='tab:orange',
                                          linewidth=2.0, linestyle=':', label='Impacts')
    ax_impact.set_ylim(0, max(len(impact_events) + 3, 5))

    lines_r, labels_r = ax_right.get_legend_handles_labels()
    lines_i, labels_i = ax_impact.get_legend_handles_labels()
    ax_right.legend(lines_r + lines_i, labels_r + labels_i, loc='upper right', fontsize=8)

    # ---- 帧序列 ----
    FLASH_FRAMES = 4
    base_indices = list(range(0, total_frames, PLOT_INTERVAL))
    if base_indices[-1] != total_frames - 1:
        base_indices.append(total_frames - 1)

    display_frames = []
    for idx in base_indices:
        has_impact = idx in impact_by_step
        if has_impact:
            pairs_i = impact_by_step.get(idx, [])
            for flash_i in range(FLASH_FRAMES):
                if flash_i % 2 == 0:
                    display_frames.append((idx, pairs_i))
                else:
                    display_frames.append((idx, []))
        display_frames.append((idx, None))

    def init():
        artists = (drone_traj_lines + target_traj_lines +
                   drone_icons + drone_labels +
                   target_stars + target_hp_labels +
                   impact_rings + explosion_circles +
                   [fc for fc in follow_circles if fc is not None] +
                   [speed_panel,
                    alive_drones_line, alive_targets_line,
                    impact_count_line, info_text])
        return artists

    def animate(frame_i):
        if frame_i < len(display_frames):
            idx, impact_pairs = display_frames[frame_i]
        else:
            idx = base_indices[-1]
            impact_pairs = None

        t = idx * DT
        alive_now = alive_hist[idx]
        target_alive_now = target_alive_hist[idx]
        hp_now = hp_hist[idx]
        assign_now = assign_hist[idx] if assign_hist is not None else None

        # ---- 无人机轨迹 ----
        for i in range(N_DRONES):
            # 自适应降采样：最多 1200 点，画面清晰无空缺
            stride = max(1, (idx + 1) // 3000)
            drone_traj_lines[i].set_data(traj[:idx + 1:stride, i, 0],
                                         traj[:idx + 1:stride, i, 1])
            if not alive_now[i]:
                drone_traj_lines[i].set_alpha(0.12)

        # ---- 无人机图标 + 编号 ----
        for i in range(N_DRONES):
            if alive_now[i]:
                x, y = traj[idx, i, 0], traj[idx, i, 1]
                # 图标颜色 = 同组目标色
                drone_icons[i].set_data([x], [y])
                drone_icons[i].set_color(DRONE_COLOR.get(i, 'gray'))
                drone_icons[i].set_visible(True)
                # 更新编号文字位置
                drone_labels[i].set_position((x, y))
                drone_labels[i].set_visible(True)
            else:
                drone_icons[i].set_visible(False)
                drone_labels[i].set_visible(False)

        # ---- 速度面板（始终20架，死亡= -- / ☠对手）----
        if spd_history is not None:
            spd_now = spd_history[idx]
            # 构建死因查找表
            kill_partner = {}  # drone_i → partner_j (互毁对手)
            for (s, di, dj, _) in drone_kill_events:
                if s <= idx:
                    kill_partner[di] = dj
                    kill_partner[dj] = di
            parts = []
            for i in range(N_DRONES):
                pre = 'S' if DRONE_TYPE.get(i) == 'scout' else ' '
                if alive_now[i]:
                    parts.append(f"{pre}{i:>2}:{spd_now[i]:>4.0f}")
                elif i in kill_partner:
                    parts.append(f"{pre}{i+1:>2}:☠{kill_partner[i]+1:>2}")
                else:
                    parts.append(f"{pre}{i+1:>2}:  --")
            lines = ["SPEEDS (m/s)"]
            for k in range(0, len(parts), 5):
                lines.append("  ".join(parts[k:k+5]))
            speed_panel.set_text("\n".join(lines))
        else:
            speed_panel.set_text("")

        # ---- 目标轨迹 ----
        for t in range(N_TARGETS):
            target_traj_lines[t].set_data(target_traj[:idx + 1:stride, t, 0],
                                          target_traj[:idx + 1:stride, t, 1])

        # ---- 目标星形 + HP 标签 ----
        for t in range(N_TARGETS):
            if target_alive_now[t]:
                tx, ty = target_traj[idx, t, 0], target_traj[idx, t, 1]
                target_stars[t].set_data([tx], [ty])
                target_stars[t].set_visible(True)
                # HP 标签：偏移到星形右上方
                hp_lbl = target_hp_labels[t]
                hp_lbl.set_position((tx + 28, ty + 28))
                hp_lbl.set_text(str(hp_now[t]))
                hp_lbl.set_visible(True)
                hp_lbl.set_bbox(dict(boxstyle='circle,pad=0.35',
                                     facecolor=TARGET_COLORS[t],
                                     edgecolor='white', linewidth=0.8))
            else:
                target_stars[t].set_visible(False)
                target_hp_labels[t].set_visible(False)

        # ---- 撞击闪光 ----
        for i in range(N_DRONES):
            impact_rings[i].set_visible(False)

        if impact_pairs is not None:
            for (di, _ti) in impact_pairs:
                if alive_now[di]:
                    impact_rings[di].set_data([traj[idx, di, 0]], [traj[idx, di, 1]])
                    impact_rings[di].set_visible(True)

        # ---- 爆炸范围圆圈 ----
        for i in range(N_DRONES):
            if alive_now[i]:
                explosion_circles[i].set_data([traj[idx, i, 0]], [traj[idx, i, 1]])
                explosion_circles[i].set_visible(True)
            else:
                explosion_circles[i].set_visible(False)

        # ---- 侦察机跟随范围虚线圆 ----
        fc_count = 0
        for i in range(N_DRONES):
            if follow_circles[i] is not None:
                if alive_now[i]:
                    follow_circles[i].center = (traj[idx, i, 0], traj[idx, i, 1])
                    follow_circles[i].set_visible(True)
                else:
                    follow_circles[i].set_visible(False)
                fc_count += 1

        # ---- 信息文本 ----
        alive_d = np.sum(alive_now)
        alive_t = np.sum(target_alive_now)
        n_impacts = len([e for e in impact_events if e[0] <= idx])
        info_text.set_text(
            f"Time:       {t:.1f} s\n"
            f"Step:       {idx}\n"
            f"Alive UAV:  {alive_d}/{N_DRONES}\n"
            f"Alive Tgt:  {alive_t}/{N_TARGETS}\n"
            f"Impacts:    {n_impacts}\n"
            f"Target HP:  {hp_now.tolist()}\n"
            f"Outcome:    {result['outcome'].upper()}"
        )

        # ---- 右图 ----
        t_vals = np.arange(idx + 1) * DT
        alive_drones_ts = np.sum(alive_hist[:idx + 1], axis=1)
        alive_targets_ts = np.sum(target_alive_hist[:idx + 1], axis=1)
        impact_ts = [len([e for e in impact_events if e[0] <= s])
                     for s in range(idx + 1)]

        alive_drones_line.set_data(t_vals, alive_drones_ts)
        alive_targets_line.set_data(t_vals, alive_targets_ts)
        impact_count_line.set_data(t_vals, impact_ts)
        ax_right.set_xlim(0, max((total_frames - 1) * DT, 1))

        return (drone_traj_lines + target_traj_lines +
                drone_icons + drone_labels +
                target_stars + target_hp_labels +
                impact_rings + explosion_circles +
                [fc for fc in follow_circles if fc is not None] +
                [speed_panel,
                 alive_drones_line, alive_targets_line,
                 impact_count_line, info_text])

    ani = animation.FuncAnimation(
        fig, animate, init_func=init,
        frames=len(display_frames),
        interval=25,
        blit=False,
        repeat=False,
    )

    if drone_collisions:
        print(f"\n  机间碰撞摘要: {len(drone_collisions)} 次")
    if impact_events:
        print(f"  撞击事件摘要: {len(impact_events)} 次")

    plt.tight_layout()
    plt.show()
    return ani


# ==============================================================================
# GIF 导出
# ==============================================================================

def export_direct(result, mp4_file='m3_simulation_gpu.mp4',
                  video_fps=32, video_interval=10):
    """直接渲染导出 — 跳过 FuncAnimation，GPU 加速。"""
    import subprocess
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from matplotlib.lines import Line2D

    traj = result['trajectory']
    target_traj = result['target_trajectory']
    alive_hist = result['alive_history']
    target_alive_hist = result['target_alive_history']
    hp_hist = result['target_hp_history']
    spd_history = result.get('speed_history')
    total_frames = len(traj)

    impact_by_step = {}
    for (step, i, t, _, _) in result.get('impact_events', []):
        impact_by_step.setdefault(step, []).append((i, t))

    # ==== 创建图形 ====
    fig = plt.figure(figsize=(22, 10), dpi=100)
    ax = fig.add_axes([0.045, 0.08, 0.64, 0.84])
    ax_panel = fig.add_axes([0.72, 0.08, 0.25, 0.84])
    llm_command_events = result.get('llm_command_events', [])
    ax.set_xlim(BOUNDARY_MIN[0]-50, BOUNDARY_MAX[0]+50)
    ax.set_ylim(BOUNDARY_MIN[1]-50, BOUNDARY_MAX[1]+50)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=MEDIUM_BOUNDARY, color='cyan', ls='--', lw=1.5, alpha=0.5)

    # 目标元素
    target_lines = [ax.plot([], [], '--', lw=1.2, alpha=0.4, color=TARGET_COLORS[t])[0] for t in range(N_TARGETS)]
    target_stars = [ax.plot([], [], '*', ms=20, color=TARGET_COLORS[t], mec='black', mew=0.8, zorder=10)[0] for t in range(N_TARGETS)]
    target_hp_labels = [ax.text(0, 0, '', ha='center', va='center', fontsize=TARGET_HP_FONTSIZE, fontweight='bold', color='black', zorder=12, visible=False) for _ in range(N_TARGETS)]

    # 无人机元素
    drone_lines = [ax.plot([], [], '-', lw=0.6, alpha=0.35, color='gray')[0] for _ in range(N_DRONES)]
    drone_dots = []
    for i in range(N_DRONES):
        ms = 28 if DRONE_TYPE.get(i) == 'scout' else 18  # 侦察机大到可见，打击机加大
        dot = ax.plot([], [], 'o', ms=ms, color=DRONE_COLOR.get(i,'gray'),
                      mec='white', mew=0.5, zorder=8)[0]
        drone_dots.append(dot)
    drone_labels = [ax.text(0, 0, str(i), ha='center', va='center', fontsize=DRONE_LABEL_FONTSIZE, fontweight='bold', color='white', zorder=9, visible=False) for i in range(N_DRONES)]

    # 爆炸范围圆（仅打击机，侦察机自身标记即是实体）
    explosion_circles = []
    for i in range(N_DRONES):
        if DRONE_TYPE.get(i) == 'striker':
            r = STRIKER_EXPLOSION_RANGE
            color = DRONE_COLOR.get(i, 'gray')
            c = Circle((0,0), r, fill=True, fc=color, ec=color, lw=1.2,
                       alpha=EXPLOSION_CIRCLE_ALPHA, zorder=5, visible=False)
            ax.add_patch(c)
            explosion_circles.append(c)
        else:
            explosion_circles.append(None)  # 侦察机不画额外圈

    # 跟随圈（灰黑色虚线，独立透明度）
    follow_circles = []
    for i in range(N_DRONES):
        if DRONE_TYPE.get(i)=='scout':
            c = Circle((0,0), FOLLOW_DISTANCE, fill=False, ls='--', ec='#444444', lw=1.8,
                       alpha=FOLLOW_CIRCLE_ALPHA, zorder=4, visible=False)
            ax.add_patch(c)
            follow_circles.append(c)
        else:
            follow_circles.append(None)

    # 信息框
    info_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, fontsize=7.5, va='top', fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))

    # 速度面板
    speed_panel = ax.text(0.02, 0.02, '', transform=ax.transAxes, fontsize=8.5, va='bottom', fontfamily='monospace', zorder=0, bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='#ccc', alpha=0.88))

    # 撞击环
    impact_rings = [ax.plot([], [], 'o', ms=32, mfc='none', mec='yellow', mew=4, zorder=14, alpha=0.95, visible=False)[0] for _ in range(N_DRONES)]

    _draw_llm_command_panel(ax_panel, 0, llm_command_events)

    # ==== 预备 ffmpeg 进程 (NVENC GPU 硬编码) ====
    ffmpeg_bin = shutil.which('ffmpeg')
    if ffmpeg_bin is None:
        conda_prefix = os.environ.get('CONDA_PREFIX')
        if conda_prefix:
            candidate = os.path.join(conda_prefix, 'Library', 'bin', 'ffmpeg.exe')
            if os.path.exists(candidate):
                ffmpeg_bin = candidate
    if ffmpeg_bin is None:
        candidate = os.path.join(sys.prefix, 'Library', 'bin', 'ffmpeg.exe')
        if os.path.exists(candidate):
            ffmpeg_bin = candidate
    if ffmpeg_bin is None:
        candidate = r'D:\Apps_Files\Anaconda_Files\AnacondaEnvs\uav-llm-sim\Library\bin\ffmpeg.exe'
        if os.path.exists(candidate):
            ffmpeg_bin = candidate
    if ffmpeg_bin is None:
        raise RuntimeError("未找到 ffmpeg。请先激活 Conda 环境 uav-llm-sim，或将 ffmpeg 加入 PATH。")

    ffmpeg_lib = os.path.dirname(ffmpeg_bin)
    env = os.environ.copy()
    env['PATH'] = ffmpeg_lib + os.pathsep + env.get('PATH', '')

    w, h = fig.canvas.get_width_height()
    ffmpeg_cmd = [
        ffmpeg_bin, '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{w}x{h}', '-pix_fmt', 'rgba', '-r', str(video_fps),
        '-i', 'pipe:0', '-c:v', 'h264_nvenc', '-preset', 'p1', '-tune', 'll',
        '-pix_fmt', 'yuv420p', mp4_file
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, env=env,
                            stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)

    # ==== 逐帧渲染 ====
    video_frame_idx = 0

    total_video_frames = len(range(0, total_frames, video_interval))
    bar_width = 40
    t0 = time.time()
    for fi, idx in enumerate(range(0, total_frames, video_interval)):
        stride = max(1, idx // 3000)
        an = alive_hist[idx]
        ta = target_alive_hist[idx]
        hn = hp_hist[idx]

        # 无人机轨迹 + 图标
        for i in range(N_DRONES):
            drone_lines[i].set_data(traj[:idx+1:stride, i, 0], traj[:idx+1:stride, i, 1])
            if an[i]:
                drone_dots[i].set_data([traj[idx,i,0]], [traj[idx,i,1]])
                drone_dots[i].set_visible(True)
                drone_labels[i].set_position((traj[idx,i,0], traj[idx,i,1]))
                drone_labels[i].set_visible(True)
                if explosion_circles[i] is not None:
                    explosion_circles[i].center = (traj[idx,i,0], traj[idx,i,1])
                    explosion_circles[i].set_visible(True)
            else:
                drone_dots[i].set_visible(False)
                drone_labels[i].set_visible(False)
                if explosion_circles[i] is not None:
                    explosion_circles[i].set_visible(False)
                drone_lines[i].set_alpha(0.12)

        # 目标
        for t in range(N_TARGETS):
            target_lines[t].set_data(target_traj[:idx+1:stride, t, 0], target_traj[:idx+1:stride, t, 1])
            if ta[t]:
                tx, ty = target_traj[idx,t,0], target_traj[idx,t,1]
                target_stars[t].set_data([tx], [ty])
                target_stars[t].set_visible(True)
                target_hp_labels[t].set_position((tx+28, ty+28))
                target_hp_labels[t].set_text(str(hn[t]))
                target_hp_labels[t].set_visible(True)
            else:
                target_stars[t].set_visible(False)
                target_hp_labels[t].set_visible(False)

        # 跟随圈
        for i in range(N_DRONES):
            if follow_circles[i] is not None:
                if an[i]:
                    follow_circles[i].center = (traj[idx,i,0], traj[idx,i,1])
                    follow_circles[i].set_visible(True)
                else:
                    follow_circles[i].set_visible(False)

        # 撞击闪光
        impact_set = {di for (di,_) in impact_by_step.get(idx, [])}
        for i in range(N_DRONES):
            impact_rings[i].set_visible(i in impact_set and an[i])
            if i in impact_set and an[i]:
                impact_rings[i].set_data([traj[idx,i,0]], [traj[idx,i,1]])

        # 速度面板
        if spd_history is not None:
            spd = spd_history[idx]
            parts = []
            for i in range(N_DRONES):
                pre = 'S' if DRONE_TYPE.get(i)=='scout' else ' '
                if an[i]: parts.append(f"{pre}{i+1:>2}:{spd[i]:>4.0f}")
                else: parts.append(f"{pre}{i+1:>2}:  --")
            lines = ["SPEEDS (m/s)"] + ["  ".join(parts[k:k+5]) for k in range(0,len(parts),5)]
            speed_panel.set_text("\n".join(lines))

        info_text.set_text(f"Time: {idx*DT:.0f}s | Alive: {np.sum(an)}UAV / {np.sum(ta)}Tgt | Outcome: {result['outcome'].upper()}")
        _draw_llm_command_panel(ax_panel, idx, llm_command_events)

        # 渲染 + 写管道
        fig.canvas.draw()
        buf = np.array(fig.canvas.buffer_rgba())
        try:
            proc.stdin.write(buf.data)
            video_frame_idx += 1
        except BrokenPipeError:
            break

        # 进度条
        elapsed = time.time() - t0
        pct = (fi + 1) / total_video_frames
        filled = int(bar_width * pct)
        bar = '#' * filled + '-' * (bar_width - filled)
        eta = elapsed / pct - elapsed if pct > 0 else 0
        print(f'\r  [{bar}] {pct*100:.0f}%  {fi+1}/{total_video_frames} '
              f'| {elapsed:.0f}s / ETA {eta:.0f}s   ', end='', flush=True)

    print()  # 换行
    proc.stdin.close()
    proc.wait()
    t1 = time.time()

    plt.close(fig)
    print(f"\n  视频: {mp4_file} ({video_frame_idx}帧, {t1-t0:.1f}s)")


def export_gif_gpu(result, filename='m3_simulation_gpu.gif',
                   gif_fps=20, gif_interval=15):
    """直接渲染导出 GIF — 使用 QtAgg 后端渲染，跳过 FuncAnimation。"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from PIL import Image

    traj = result['trajectory']
    target_traj = result['target_trajectory']
    alive_hist = result['alive_history']
    target_alive_hist = result['target_alive_history']
    hp_hist = result['target_hp_history']
    spd_history = result.get('speed_history')
    total_frames = len(traj)

    impact_by_step = {}
    for (step, i, t, _, _) in result.get('impact_events', []):
        impact_by_step.setdefault(step, []).append((i, t))

    fig = plt.figure(figsize=(22, 10), dpi=80)
    ax = fig.add_axes([0.045, 0.08, 0.64, 0.84])
    ax_panel = fig.add_axes([0.72, 0.08, 0.25, 0.84])
    llm_command_events = result.get('llm_command_events', [])
    ax.set_xlim(BOUNDARY_MIN[0] - 50, BOUNDARY_MAX[0] + 50)
    ax.set_ylim(BOUNDARY_MIN[1] - 50, BOUNDARY_MAX[1] + 50)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=MEDIUM_BOUNDARY, color='cyan', ls='--', lw=1.5, alpha=0.5)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Milestone 3 — UAV Strike Game (GPU GIF)")

    target_lines = [ax.plot([], [], '--', lw=1.2, alpha=0.4, color=TARGET_COLORS[t])[0] for t in range(N_TARGETS)]
    target_stars = [ax.plot([], [], '*', ms=20, color=TARGET_COLORS[t], mec='black', mew=0.8, zorder=10)[0] for t in range(N_TARGETS)]
    target_hp_labels = [
        ax.text(0, 0, '', ha='center', va='center', fontsize=TARGET_HP_FONTSIZE,
                fontweight='bold', color='white', zorder=12, visible=False)
        for _ in range(N_TARGETS)
    ]

    drone_lines = [ax.plot([], [], '-', lw=0.6, alpha=0.35, color='gray')[0] for _ in range(N_DRONES)]
    drone_dots = []
    for i in range(N_DRONES):
        ms = 26 if DRONE_TYPE.get(i) == 'scout' else 17
        dot = ax.plot([], [], 'o', ms=ms, color=DRONE_COLOR.get(i, 'gray'),
                      mec='white', mew=0.5, zorder=8)[0]
        drone_dots.append(dot)
    drone_labels = [
        ax.text(0, 0, str(i), ha='center', va='center', fontsize=DRONE_LABEL_FONTSIZE,
                fontweight='bold', color='white', zorder=9, visible=False)
        for i in range(N_DRONES)
    ]

    explosion_circles = []
    for i in range(N_DRONES):
        if DRONE_TYPE.get(i) == 'striker':
            color = DRONE_COLOR.get(i, 'gray')
            circle = Circle((0, 0), STRIKER_EXPLOSION_RANGE, fill=True,
                            fc=color, ec=color, lw=1.2,
                            alpha=EXPLOSION_CIRCLE_ALPHA, zorder=5, visible=False)
            ax.add_patch(circle)
            explosion_circles.append(circle)
        else:
            explosion_circles.append(None)

    follow_circles = []
    for i in range(N_DRONES):
        if DRONE_TYPE.get(i) == 'scout':
            circle = Circle((0, 0), FOLLOW_DISTANCE, fill=False, ls='--',
                            ec='#444444', lw=1.8,
                            alpha=FOLLOW_CIRCLE_ALPHA, zorder=4, visible=False)
            ax.add_patch(circle)
            follow_circles.append(circle)
        else:
            follow_circles.append(None)

    impact_rings = [
        ax.plot([], [], 'o', ms=32, mfc='none', mec='yellow',
                mew=4, zorder=14, alpha=0.95, visible=False)[0]
        for _ in range(N_DRONES)
    ]
    info_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, fontsize=7.5,
                        va='top', fontfamily='monospace',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))
    speed_panel = ax.text(0.02, 0.02, '', transform=ax.transAxes, fontsize=8.0,
                          va='bottom', fontfamily='monospace', zorder=0,
                          bbox=dict(boxstyle='round,pad=0.5',
                                    facecolor='white', edgecolor='#cccccc',
                                    alpha=0.88))

    _draw_llm_command_panel(ax_panel, 0, llm_command_events)

    frame_indices = list(range(0, total_frames, gif_interval))
    if frame_indices[-1] != total_frames - 1:
        frame_indices.append(total_frames - 1)

    frames = []
    bar_width = 40
    t0 = time.time()
    for fi, idx in enumerate(frame_indices):
        stride = max(1, idx // 3000)
        an = alive_hist[idx]
        ta = target_alive_hist[idx]
        hn = hp_hist[idx]

        for i in range(N_DRONES):
            drone_lines[i].set_data(traj[:idx + 1:stride, i, 0],
                                    traj[:idx + 1:stride, i, 1])
            if an[i]:
                x, y = traj[idx, i, 0], traj[idx, i, 1]
                drone_dots[i].set_data([x], [y])
                drone_dots[i].set_visible(True)
                drone_labels[i].set_position((x, y))
                drone_labels[i].set_visible(True)
                if explosion_circles[i] is not None:
                    explosion_circles[i].center = (x, y)
                    explosion_circles[i].set_visible(True)
            else:
                drone_dots[i].set_visible(False)
                drone_labels[i].set_visible(False)
                if explosion_circles[i] is not None:
                    explosion_circles[i].set_visible(False)
                drone_lines[i].set_alpha(0.12)

        for t in range(N_TARGETS):
            target_lines[t].set_data(target_traj[:idx + 1:stride, t, 0],
                                     target_traj[:idx + 1:stride, t, 1])
            if ta[t]:
                tx, ty = target_traj[idx, t, 0], target_traj[idx, t, 1]
                target_stars[t].set_data([tx], [ty])
                target_stars[t].set_visible(True)
                target_hp_labels[t].set_position((tx + 28, ty + 28))
                target_hp_labels[t].set_text(str(hn[t]))
                target_hp_labels[t].set_bbox(dict(boxstyle='circle,pad=0.35',
                                                  facecolor=TARGET_COLORS[t],
                                                  edgecolor='white', linewidth=0.8))
                target_hp_labels[t].set_visible(True)
            else:
                target_stars[t].set_visible(False)
                target_hp_labels[t].set_visible(False)

        for i in range(N_DRONES):
            if follow_circles[i] is not None:
                if an[i]:
                    follow_circles[i].center = (traj[idx, i, 0], traj[idx, i, 1])
                    follow_circles[i].set_visible(True)
                else:
                    follow_circles[i].set_visible(False)

        impact_set = {di for (di, _) in impact_by_step.get(idx, [])}
        for i in range(N_DRONES):
            visible = i in impact_set
            impact_rings[i].set_visible(visible)
            if visible:
                impact_rings[i].set_data([traj[idx, i, 0]], [traj[idx, i, 1]])

        if spd_history is not None:
            spd = spd_history[idx]
            parts = []
            for i in range(N_DRONES):
                pre = 'S' if DRONE_TYPE.get(i) == 'scout' else ' '
                parts.append(f"{pre}{i:>2}:{spd[i]:>4.0f}" if an[i] else f"{pre}{i:>2}:  --")
            speed_panel.set_text("\n".join(["SPEEDS (m/s)"] +
                                           ["  ".join(parts[k:k + 5])
                                            for k in range(0, len(parts), 5)]))

        info_text.set_text(
            f"Time: {idx * DT:.1f}s | Alive: {np.sum(an)}UAV / {np.sum(ta)}Tgt | "
            f"Impacts: {len([e for e in result.get('impact_events', []) if e[0] <= idx])} | "
            f"Outcome: {result['outcome'].upper()}"
        )
        _draw_llm_command_panel(ax_panel, idx, llm_command_events)

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        image = Image.fromarray(rgba[..., :3]).convert(
            'P', palette=Image.Palette.ADAPTIVE, colors=256
        )
        frames.append(image)

        elapsed = time.time() - t0
        pct = (fi + 1) / len(frame_indices)
        filled = int(bar_width * pct)
        bar = '#' * filled + '-' * (bar_width - filled)
        eta = elapsed / pct - elapsed if pct > 0 else 0
        print(f'\r  [{bar}] {pct*100:.0f}%  {fi+1}/{len(frame_indices)} '
              f'| {elapsed:.0f}s / ETA {eta:.0f}s   ', end='', flush=True)

    print()
    duration_ms = int(1000 / gif_fps)
    frames[0].save(filename, save_all=True, append_images=frames[1:],
                   duration=duration_ms, loop=0, optimize=False)
    plt.close(fig)
    print(f"\n  GIF(GPU渲染) 已导出至: {filename} ({len(frames)}帧)")


def export_gif(result, filename='m3_simulation.gif'):
    """M3 GIF 导出 — 目标分色+HP数字，无人机编号圆圈。"""
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    from matplotlib.animation import PillowWriter

    traj = result['trajectory']
    target_traj = result['target_trajectory']
    alive_hist = result['alive_history']
    target_alive_hist = result['target_alive_history']
    hp_hist = result['target_hp_history']
    assign_hist = None  # 团队架构版不需要
    drone_collisions = result.get('drone_collisions', [])
    drone_kill_events = result.get('drone_kill_events', [])
    impact_events = result.get('impact_events', [])
    total_frames = len(traj)

    TARGET_COLORS = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']

    impact_by_step = {}
    for (step, i, t, _, _) in impact_events:
        impact_by_step.setdefault(step, []).append((i, t))

    fig = plt.figure(figsize=(22, 10), dpi=72)
    fig.suptitle("Milestone 3 — UAV Strike Game", fontsize=15, fontweight='bold')

    # --- 左图 ---
    ax_traj = fig.add_subplot(1, 2, 1)
    ax_traj.set_xlabel("X (m)"); ax_traj.set_ylabel("Y (m)")
    ax_traj.set_title("2D Battlefield — Coloured by Target Assignment")
    ax_traj.set_aspect('equal'); ax_traj.grid(True, alpha=0.3)
    ax_traj.set_xlim(BOUNDARY_MIN[0] - 50, BOUNDARY_MAX[0] + 50)
    ax_traj.set_ylim(BOUNDARY_MIN[1] - 50, BOUNDARY_MAX[1] + 50)
    ax_traj.axhline(y=MEDIUM_BOUNDARY, color='cyan', linestyle='--', linewidth=1.5, alpha=0.5)

    # 目标
    target_traj_lines = []; target_stars = []; target_hp_labels = []
    for t in range(N_TARGETS):
        c = TARGET_COLORS[t]
        (tl,) = ax_traj.plot([], [], '--', lw=1.2, alpha=0.4, color=c)
        target_traj_lines.append(tl)
        (s,) = ax_traj.plot([], [], '*', markersize=20, color=c,
                           markeredgecolor='black', markeredgewidth=0.8, zorder=10)
        target_stars.append(s)
        hp_lbl = ax_traj.text(0, 0, '', ha='center', va='center', fontsize=8,
                              fontweight='bold', color='white', zorder=12)
        hp_lbl.set_visible(False); target_hp_labels.append(hp_lbl)

    # 无人机 — 图标圆 + 编号文字 + 速度标签
    drone_traj_lines = []; drone_icons = []; drone_labels = []
    drone_speed_labels = []
    for i in range(N_DRONES):
        (tl,) = ax_traj.plot([], [], '-', lw=0.6, alpha=0.35, color='gray')
        drone_traj_lines.append(tl)
        (dot,) = ax_traj.plot([], [], 'o', markersize=11, color='gray',
                              markeredgecolor='white', markeredgewidth=0.5, zorder=8)
        drone_icons.append(dot)
        lbl = ax_traj.text(0, 0, str(i + 1), ha='center', va='center',
                           fontsize=6, fontweight='bold', color='white', zorder=9)
        lbl.set_visible(False); drone_labels.append(lbl)
        # 速度标签
        sl = ax_traj.text(0, 0, '', ha='left', va='bottom', fontsize=5,
                          color='white', zorder=7,
                          bbox=dict(boxstyle='round,pad=0.1', facecolor='black', alpha=0.55))
        sl.set_visible(False); drone_speed_labels.append(sl)

    # 碰撞 / 撞击环
    collision_rings = []; impact_rings = []
    for i in range(N_DRONES):
        (cr,) = ax_traj.plot([], [], 'o', ms=22, mfc='none', mec='red', mew=3.5, zorder=13, alpha=0.9)
        cr.set_visible(False); collision_rings.append(cr)
        (ir,) = ax_traj.plot([], [], 'o', ms=32, mfc='none', mec='yellow', mew=4, zorder=14, alpha=0.95)
        ir.set_visible(False); impact_rings.append(ir)

    ax_traj.scatter(traj[0, :, 0], traj[0, :, 1], marker='o', s=15, c='black', alpha=0.3, zorder=3)
    info_text = ax_traj.text(0.02, 0.98, '', transform=ax_traj.transAxes,
                             fontsize=7.5, verticalalignment='top', fontfamily='monospace',
                             bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))

    # --- 右图 ---
    ax_right = fig.add_subplot(1, 2, 2)
    ax_right.set_xlabel("Time (s)"); ax_right.set_ylabel("Count")
    ax_right.set_title("Alive Units & Impacts")
    ax_right.grid(True, alpha=0.3); ax_right.set_ylim(-0.5, N_DRONES + 1)
    (alive_ln,) = ax_right.plot([], [], color='tab:blue', lw=2)
    (tgt_ln,) = ax_right.plot([], [], color='tab:red', lw=2)
    ax_i = ax_right.twinx(); ax_i.set_ylabel("Impacts", color='tab:orange')
    (impact_ln,) = ax_i.plot([], [], color='tab:orange', lw=2, ls=':')
    ax_i.set_ylim(0, max(len(impact_events) + 3, 5))

    FLASH_FRAMES = 3
    base_idx = list(range(0, total_frames, PLOT_INTERVAL))
    if base_idx[-1] != total_frames - 1:
        base_idx.append(total_frames - 1)
    display_frames = []
    for idx in base_idx:
        pi = impact_by_step.get(idx, [])
        if pi:
            for f in range(FLASH_FRAMES):
                if f % 2 == 0:
                    display_frames.append((idx, pi))
                else:
                    display_frames.append((idx, []))
        display_frames.append((idx, None))

    def animate_gif(frame_i):
        if frame_i < len(display_frames):
            idx, ip = display_frames[frame_i]
        else:
            idx, ip = base_idx[-1], None
        an = alive_hist[idx]; ta = target_alive_hist[idx]; hn = hp_hist[idx]
        asgn = assign_hist[idx] if assign_hist is not None else None

        for i in range(N_DRONES):
            # 自适应降采样：最多 1200 点，画面清晰无空缺
            stride = max(1, (idx + 1) // 3000)
            drone_traj_lines[i].set_data(traj[:idx + 1:stride, i, 0],
                                         traj[:idx + 1:stride, i, 1])
            if an[i]:
                tgt = asgn[i] if asgn is not None else 0
                drone_icons[i].set_data([traj[idx, i, 0]], [traj[idx, i, 1]])
                drone_icons[i].set_color(DRONE_COLOR.get(i, 'gray'))
                drone_icons[i].set_visible(True)
                drone_labels[i].set_position((traj[idx, i, 0], traj[idx, i, 1]))
                drone_labels[i].set_visible(True)
            else:
                drone_icons[i].set_visible(False)
                drone_labels[i].set_visible(False)
                drone_traj_lines[i].set_alpha(0.12)

        for t in range(N_TARGETS):
            target_traj_lines[t].set_data(target_traj[:idx + 1:stride, t, 0],
                                          target_traj[:idx + 1:stride, t, 1])
            if ta[t]:
                tx, ty = target_traj[idx, t, 0], target_traj[idx, t, 1]
                target_stars[t].set_data([tx], [ty]); target_stars[t].set_visible(True)
                hp_lbl = target_hp_labels[t]
                hp_lbl.set_position((tx + 28, ty + 28))
                hp_lbl.set_text(str(hn[t])); hp_lbl.set_visible(True)
                hp_lbl.set_bbox(dict(boxstyle='circle,pad=0.35',
                                     facecolor=TARGET_COLORS[t],
                                     edgecolor='white', linewidth=0.8))
            else:
                target_stars[t].set_visible(False); target_hp_labels[t].set_visible(False)

        for i in range(N_DRONES):
            impact_rings[i].set_visible(False)
        if ip is not None:
            for (di, _) in ip:
                if an[di]:
                    impact_rings[di].set_data([traj[idx, di, 0]], [traj[idx, di, 1]])
                    impact_rings[di].set_visible(True)

        info_text.set_text(
            f"Time:    {idx*DT:.1f}s\nAlive:   {np.sum(an)}UAV / {np.sum(ta)}Tgt\n"
            f"Impacts: {len([e for e in impact_events if e[0]<=idx])}\nHP:      {hn.tolist()}")
        tv = np.arange(idx + 1) * DT
        alive_ln.set_data(tv, np.sum(alive_hist[:idx + 1], axis=1))
        tgt_ln.set_data(tv, np.sum(target_alive_hist[:idx + 1], axis=1))
        impact_ln.set_data(tv, [len([e for e in impact_events if e[0]<=s]) for s in range(idx+1)])
        ax_right.set_xlim(0, max((total_frames - 1) * DT, 1))
        return (drone_traj_lines + target_traj_lines +
                drone_icons + drone_labels +
                target_stars + target_hp_labels +
                impact_rings +
                [alive_ln, tgt_ln, impact_ln, info_text])

    ani = animation.FuncAnimation(fig, animate_gif, frames=len(display_frames),
                                   interval=50, blit=False, repeat=False)
    writer = PillowWriter(fps=20)
    ani.save(filename, writer=writer)
    print(f"\n  GIF 已导出至: {filename}")
    plt.close(fig)


def export_video(result, filename='m3_simulation.mp4', fps=32):
    """M3 MP4 视频导出 — 可拖拽进度条回放。"""
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation

    traj = result['trajectory']
    target_traj = result['target_trajectory']
    alive_hist = result['alive_history']
    target_alive_hist = result['target_alive_history']
    hp_hist = result['target_hp_history']
    assign_hist = None  # 团队架构版不需要
    drone_collisions = result.get('drone_collisions', [])
    drone_kill_events = result.get('drone_kill_events', [])
    impact_events = result.get('impact_events', [])
    total_frames = len(traj)
    spd_history = result.get('speed_history')  # (steps, N_DRONES)

    TARGET_COLORS = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']

    impact_by_step = {}
    for (step, i, t, _, _) in impact_events:
        impact_by_step.setdefault(step, []).append((i, t))

    fig = plt.figure(figsize=(22, 10), dpi=72)
    fig.suptitle("Milestone 3 — UAV Strike Game", fontsize=15, fontweight='bold')

    ax_traj = fig.add_subplot(1, 2, 1)
    ax_traj.set_xlabel("X (m)"); ax_traj.set_ylabel("Y (m)")
    ax_traj.set_title("2D Battlefield — Coloured by Target Assignment")
    ax_traj.set_aspect('equal'); ax_traj.grid(True, alpha=0.3)
    ax_traj.set_xlim(BOUNDARY_MIN[0] - 50, BOUNDARY_MAX[0] + 50)
    ax_traj.set_ylim(BOUNDARY_MIN[1] - 50, BOUNDARY_MAX[1] + 50)
    ax_traj.axhline(y=MEDIUM_BOUNDARY, color='cyan', linestyle='--', linewidth=1.5, alpha=0.5)

    target_traj_lines = []; target_stars = []; target_hp_labels = []
    for t in range(N_TARGETS):
        c = TARGET_COLORS[t]
        (tl,) = ax_traj.plot([], [], '--', lw=1.2, alpha=0.4, color=c)
        target_traj_lines.append(tl)
        (s,) = ax_traj.plot([], [], '*', markersize=20, color=c,
                           markeredgecolor='black', markeredgewidth=0.8, zorder=10)
        target_stars.append(s)
        hp_lbl = ax_traj.text(0, 0, '', ha='center', va='center', fontsize=8,
                              fontweight='bold', color='white', zorder=12)
        hp_lbl.set_visible(False); target_hp_labels.append(hp_lbl)

    drone_traj_lines = []; drone_icons = []; drone_labels = []
    for i in range(N_DRONES):
        (tl,) = ax_traj.plot([], [], '-', lw=0.6, alpha=0.35, color='gray')
        drone_traj_lines.append(tl)
        (dot,) = ax_traj.plot([], [], 'o', markersize=11, color='gray',
                              markeredgecolor='white', markeredgewidth=0.5, zorder=8)
        drone_icons.append(dot)
        lbl = ax_traj.text(0, 0, str(i + 1), ha='center', va='center',
                           fontsize=6, fontweight='bold', color='white', zorder=9)
        lbl.set_visible(False); drone_labels.append(lbl)

    # 速度面板（左图左下角，底层不遮挡）
    speed_panel_mp4 = ax_traj.text(0.02, 0.02, '', transform=ax_traj.transAxes,
                                   fontsize=8.5, verticalalignment='bottom',
                                   fontfamily='monospace', zorder=0,
                                   bbox=dict(boxstyle='round,pad=0.5',
                                             facecolor='white', edgecolor='#cccccc',
                                             alpha=0.88))

    collision_rings = []; impact_rings = []

    collision_rings = []; impact_rings = []
    for i in range(N_DRONES):
        (cr,) = ax_traj.plot([], [], 'o', ms=22, mfc='none', mec='red', mew=3.5, zorder=13, alpha=0.9)
        cr.set_visible(False); collision_rings.append(cr)
        (ir,) = ax_traj.plot([], [], 'o', ms=32, mfc='none', mec='yellow', mew=4, zorder=14, alpha=0.95)
        ir.set_visible(False); impact_rings.append(ir)

    ax_traj.scatter(traj[0, :, 0], traj[0, :, 1], marker='o', s=15, c='black', alpha=0.3, zorder=3)
    info_text = ax_traj.text(0.02, 0.98, '', transform=ax_traj.transAxes,
                             fontsize=7.5, verticalalignment='top', fontfamily='monospace',
                             bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))

    ax_right = fig.add_subplot(1, 2, 2)
    ax_right.set_xlabel("Time (s)"); ax_right.set_ylabel("Count")
    ax_right.set_title("Alive Units & Impacts")
    ax_right.grid(True, alpha=0.3); ax_right.set_ylim(-0.5, N_DRONES + 1)
    (alive_ln,) = ax_right.plot([], [], color='tab:blue', lw=2)
    (tgt_ln,) = ax_right.plot([], [], color='tab:red', lw=2)
    ax_i = ax_right.twinx(); ax_i.set_ylabel("Impacts", color='tab:orange')
    (impact_ln,) = ax_i.plot([], [], color='tab:orange', lw=2, ls=':')
    ax_i.set_ylim(0, max(len(impact_events) + 3, 5))

    # 帧序列 — 视频帧率更高，跳过更少
    VIDEO_PLOT_INTERVAL = 10  # 视频帧间隔（8000步→800帧）
    base_idx = list(range(0, total_frames, VIDEO_PLOT_INTERVAL))
    if base_idx[-1] != total_frames - 1:
        base_idx.append(total_frames - 1)

    display_frames = []
    for idx in base_idx:
        pi = impact_by_step.get(idx, [])
        if pi:
            for f in range(2):
                if f % 2 == 0:
                    display_frames.append((idx, pi))
                else:
                    display_frames.append((idx, []))
        display_frames.append((idx, None))

    def animate_video(frame_i):
        if frame_i < len(display_frames):
            idx, ip = display_frames[frame_i]
        else:
            idx, ip = base_idx[-1], None
        an = alive_hist[idx]; ta = target_alive_hist[idx]; hn = hp_hist[idx]
        asgn = assign_hist[idx] if assign_hist is not None else None

        for i in range(N_DRONES):
            # 自适应降采样：最多 1200 点，画面清晰无空缺
            stride = max(1, (idx + 1) // 3000)
            drone_traj_lines[i].set_data(traj[:idx + 1:stride, i, 0],
                                         traj[:idx + 1:stride, i, 1])
            if an[i]:
                tgt = asgn[i] if asgn is not None else 0
                x, y = traj[idx, i, 0], traj[idx, i, 1]
                drone_icons[i].set_data([x], [y])
                drone_icons[i].set_color(DRONE_COLOR.get(i, 'gray'))
                drone_icons[i].set_visible(True)
                drone_labels[i].set_position((x, y))
                drone_labels[i].set_visible(True)
            else:
                drone_icons[i].set_visible(False)
                drone_labels[i].set_visible(False)
                drone_traj_lines[i].set_alpha(0.12)

        # 速度面板（始终20架，死亡= -- / ☠对手）
        if spd_history is not None:
            spd_now = spd_history[idx]
            kill_partner = {}
            for (s, di, dj, _) in drone_kill_events:
                if s <= idx:
                    kill_partner[di] = dj
                    kill_partner[dj] = di
            parts = []
            for i in range(N_DRONES):
                alive_i = alive_hist[idx][i]
                pre = 'S' if DRONE_TYPE.get(i) == 'scout' else ' '
                if alive_i:
                    parts.append(f"{pre}{i:>2}:{spd_now[i]:>4.0f}")
                elif i in kill_partner:
                    parts.append(f"{pre}{i+1:>2}:☠{kill_partner[i]+1:>2}")
                else:
                    parts.append(f"{pre}{i+1:>2}:  --")
            lines = ["SPEEDS (m/s)"]
            for k in range(0, len(parts), 5):
                lines.append("  ".join(parts[k:k+5]))
            speed_panel_mp4.set_text("\n".join(lines))

        for t in range(N_TARGETS):
            target_traj_lines[t].set_data(target_traj[:idx + 1:stride, t, 0],
                                          target_traj[:idx + 1:stride, t, 1])
            if ta[t]:
                tx, ty = target_traj[idx, t, 0], target_traj[idx, t, 1]
                target_stars[t].set_data([tx], [ty]); target_stars[t].set_visible(True)
                hp_lbl = target_hp_labels[t]
                hp_lbl.set_position((tx + 28, ty + 28))
                hp_lbl.set_text(str(hn[t])); hp_lbl.set_visible(True)
                hp_lbl.set_bbox(dict(boxstyle='circle,pad=0.35',
                                     facecolor=TARGET_COLORS[t],
                                     edgecolor='white', linewidth=0.8))
            else:
                target_stars[t].set_visible(False); target_hp_labels[t].set_visible(False)

        for i in range(N_DRONES):
            impact_rings[i].set_visible(False)
        if ip is not None:
            for (di, _) in ip:
                if an[di]:
                    impact_rings[di].set_data([traj[idx, di, 0]], [traj[idx, di, 1]])
                    impact_rings[di].set_visible(True)

        info_text.set_text(
            f"Time:    {idx*DT:.1f}s\nAlive:   {np.sum(an)}UAV / {np.sum(ta)}Tgt\n"
            f"Impacts: {len([e for e in impact_events if e[0]<=idx])}\nHP:      {hn.tolist()}")
        tv = np.arange(idx + 1) * DT
        alive_ln.set_data(tv, np.sum(alive_hist[:idx + 1], axis=1))
        tgt_ln.set_data(tv, np.sum(target_alive_hist[:idx + 1], axis=1))
        impact_ln.set_data(tv, [len([e for e in impact_events if e[0]<=s]) for s in range(idx+1)])
        ax_right.set_xlim(0, max((total_frames - 1) * DT, 1))
        return (drone_traj_lines + target_traj_lines +
                drone_icons + drone_labels +
                target_stars + target_hp_labels +
                impact_rings +
                [speed_panel_mp4,
                 alive_ln, tgt_ln, impact_ln, info_text])

    import os
    ffmpeg_path = os.path.expanduser('~/.local/bin/ffmpeg')
    if os.path.exists(ffmpeg_path):
        plt.rcParams['animation.ffmpeg_path'] = ffmpeg_path

    ani = animation.FuncAnimation(fig, animate_video, frames=len(display_frames),
                                   interval=1000/fps, blit=False, repeat=False)
    writer = animation.FFMpegWriter(fps=fps, bitrate=2000)
    ani.save(filename, writer=writer)
    print(f"\n  视频已导出至: {filename}")
    plt.close(fig)


# ==============================================================================
# 入口
# ==============================================================================

if __name__ == "__main__":
    no_plot = '--no-plot' in sys.argv
    export_gif_only = '--export-gif' in sys.argv
    export_mp4_only = '--export-video' in sys.argv
    plot = '--plot' in sys.argv

    # 默认模式：导出 GIF + MP4，不弹窗
    export_all = not (no_plot or export_gif_only or export_mp4_only or plot)

    if export_all or export_mp4_only or export_gif_only:
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'  # 无头模式
        qt_font_candidates = [
            os.path.join(sys.prefix, 'fonts'),
            os.path.join(sys.prefix, 'Lib', 'site-packages', 'matplotlib', 'mpl-data', 'fonts', 'ttf'),
            r'D:\Apps_Files\Anaconda_Files\AnacondaEnvs\uav-llm-sim\fonts',
            r'D:\Apps_Files\Anaconda_Files\AnacondaEnvs\uav-llm-sim\Lib\site-packages\matplotlib\mpl-data\fonts\ttf',
        ]
        for qt_font_dir in qt_font_candidates:
            if os.path.isdir(qt_font_dir):
                os.environ['QT_QPA_FONTDIR'] = qt_font_dir
                break
        import matplotlib
        matplotlib.use('QtAgg')  # GPU 加速渲染

    result = None
    llm_md_file = make_output_filename('uav_llm_sim_llm_io', '.md')

    if export_all:
        csv_file = make_output_filename('uav_llm_sim_data', '.csv')
        mp4_file = make_output_filename('uav_llm_sim_gpu', '.mp4')
        gif_file = make_output_filename('uav_llm_sim_gpu', '.gif')
        result = run_simulation(collect_trajectory=True, csv_file=csv_file)
        export_llm_io_logs(result, llm_md_file)
        export_direct(result, mp4_file)
        export_gif_gpu(result, gif_file)
        print(f"\n  已导出(GPU): {mp4_file}, {gif_file}")
    elif export_mp4_only:
        csv_file = make_output_filename('uav_llm_sim_data', '.csv')
        mp4_file = make_output_filename('uav_llm_sim_gpu', '.mp4')
        result = run_simulation(collect_trajectory=True, csv_file=csv_file)
        export_llm_io_logs(result, llm_md_file)
        export_direct(result, mp4_file)
    elif export_gif_only:
        csv_file = make_output_filename('uav_llm_sim_data', '.csv')
        gif_file = make_output_filename('uav_llm_sim_gpu', '.gif')
        result = run_simulation(collect_trajectory=True, csv_file=csv_file)
        export_llm_io_logs(result, llm_md_file)
        export_gif_gpu(result, gif_file)
    elif no_plot:
        result = run_simulation(
            collect_trajectory=False,
            csv_file=make_output_filename('uav_llm_sim_data', '.csv'))
        export_llm_io_logs(result, llm_md_file)
        if result.get('drone_collisions'):
            print(f"\n  机间碰撞摘要: {len(result['drone_collisions'])} 次")
        if result.get('impact_events'):
            print(f"  撞击事件摘要: {len(result['impact_events'])} 次")
    else:  # --plot
        result = run_simulation(collect_trajectory=True,
                                csv_file=make_output_filename('uav_llm_sim_data', '.csv'))
        export_llm_io_logs(result, llm_md_file)
        plot_simulation_realtime(result)
