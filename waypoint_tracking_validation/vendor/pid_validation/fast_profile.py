"""User-authorized simulation-only angular envelope; baseline defaults intact."""
from dataclasses import replace, asdict
import math
from chapter4_simulation.scenario import build_fixed_scenario

LIMITS_DEG = {
    'q_abs_max_radps': 120.0,
    'r_abs_max_radps': 180.0,
    'q_angular_acceleration_abs_radps2': 360.0,
    'r_angular_acceleration_abs_radps2': 720.0,
    'angular_acceleration_max_radps2': 720.0,
}
DT_S = .01

def fast_config():
    original = build_fixed_scenario(20260824)
    mapping = dict(original.uav_motion_limits)
    mapping['friendly','air'] = replace(mapping['friendly','air'], **{k:math.radians(v) for k,v in LIMITS_DEG.items()})
    return replace(original, uav_motion_limits=mapping)

def limit_record():
    return {'classification':'user-authorized simulation parameters, not validated physical vehicle capability',
            'old':asdict(build_fixed_scenario(20260824).uav_motion_limits['friendly','air']),
            'new':asdict(fast_config().uav_motion_limits['friendly','air']),
            'angular_display_degrees':LIMITS_DEG, 'control_dt_s':DT_S,
            'unchanged':'translation limits, FLU v=p=0, quaternion propagation, original constraint enforcement, other vehicles/media'}
