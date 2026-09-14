"""主程序跨介质与模式接续能力的一对一串级控制验证。"""
from pathlib import Path
from datetime import datetime
import json
import hashlib
import numpy as np
import run_no_cylinder_escape_pair as baseline
from run_direct_waypoint_pair import DirectWaypointPairEngine
from chapter4_simulation.artifacts import _jsonable


def main():
    root=Path(__file__).resolve().parent/'cross_medium_handoff_runs'/datetime.now().strftime('%Y%m%d-%H%M%S')
    config=baseline.build_fast_angular_pair_config(duration_s=180.)
    with baseline.soft_repulsion_50m_scope(), baseline.no_forward_probe_scope(), baseline.no_cylinder_escape_scope(), baseline.bounded_pair_safety_scope():
        engine=DirectWaypointPairEngine(config,root,mode_handoff=True)
        completed=engine.run()
    output=Path(completed.output_dir)
    records=engine.direct_control_records
    (output/'cross_medium_controls.json').write_text(json.dumps(_jsonable(records),ensure_ascii=False,indent=2),encoding='utf-8')
    return summarize(output,records,config)


def summarize(output, records, config, *, postprocess=True):
    transitions=[]
    for i,r in enumerate(records):
        key=(r['reference']['planning_mode'],r['medium'])
        if i==0 or key!=(records[i-1]['reference']['planning_mode'],records[i-1]['medium']):
            transitions.append(dict(time_s=r['time_s'],planning_mode=key[0],medium=key[1]))
    report=dict(output_dir=str(output.resolve()),record_count=len(records),
        transitions=transitions,underwater_control_steps=sum(r['medium']=='underwater' for r in records),
        contract_error_steps=sum(bool(r['state_contract_errors_after']) for r in records),
        safety_call_errors=sum(r['safety_calls_this_step']!=2 for r in records),
        minimum_z_m=min((r['position_after_m'][2] for r in records),default=None),
        samples=[dict(time_s=r['time_s'],mode=r['reference']['planning_mode'],medium=r['medium'],
                      speed_mps=float(np.linalg.norm(r['world_velocity_after_mps'])),reference_speed_mps=r['reference_speed_mps'])
                 for r in records if r['time_s'] in (110.,130.,137.5,143.,150.,170.)],
        limits=_jsonable(config.uav_motion_limits),
        boundary='isolated real pair; fixed already-handed-off striker; no full multi-agent handoff validation')
    html=output/'chapter4_replay.html'
    if postprocess:
        baseline.postprocess_replay_html(html)
    manifest_path=output/'manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['sha256']['chapter4_replay.html']=hashlib.sha256(html.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    from replay_mode_display import update_replay
    update_replay(output)
    report['result']=json.loads((output/'result.json').read_text(encoding='utf-8'))
    (output/'cross_medium_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 1 if report['contract_error_steps'] or report['result'].get('termination')=='invalid' else 0


if __name__=='__main__':
    import sys
    if len(sys.argv)==2:
        output=Path(sys.argv[1]).resolve()
        allowed=(Path(__file__).resolve().parent/'cross_medium_handoff_runs').resolve()
        if not output.is_relative_to(allowed):
            raise ValueError('recovery output must be inside this experiment')
        records=json.loads((output/'cross_medium_controls.json').read_text(encoding='utf-8'))
        raise SystemExit(summarize(output,records,baseline.build_fast_angular_pair_config(duration_s=180.),postprocess=False))
    raise SystemExit(main())
