"""仅按已记录控制模式修改回放外观，原始回放JSON保持逐字节不变。"""
import hashlib
import json
import math
from pathlib import Path
import re

MARKER='task7-mode-timeline'


def mode_timeline(records):
    grouped={}
    for record in records:
        t=float(record['time_s'])
        if not math.isfinite(t):
            raise ValueError('mode timestamp must be finite')
        mode=record.get('reference',{}).get('planning_mode','unknown')
        if mode not in ('astar','potential_field'):
            mode='unknown'
        grouped.setdefault(record['unit_id'],[]).append([t,mode])
    result={}
    for unit,entries in grouped.items():
        entries.sort(key=lambda x:x[0])
        if len({e[0] for e in entries})!=len(entries):
            raise ValueError('duplicate mode timestamps')
        compact=[]
        for item in entries:
            if not compact or compact[-1][1]!=item[1]:
                compact.append(item)
        result[unit]=compact
    return result


def transform(html,records):
    from replay_ui_layout import apply_layout
    html = apply_layout(html)
    # Display-only: suppress the estimated-position ring, cross and label.
    anchor='function drawEstimates(ctx,canvas,mode) {'
    hidden=anchor+' return; /* estimate overlay hidden */'
    if hidden not in html:
        if html.count(anchor)!=1:
            raise ValueError('estimate overlay anchor count != 1')
        html=html.replace(anchor,hidden,1)
    timeline=json.dumps(mode_timeline(records),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    if f'id="{MARKER}"' in html:
        saved=re.search(r'<script id="task7-mode-timeline"[^>]*>(.*?)</script>',html,re.S)[1]
        if saved!=timeline:
            raise ValueError('existing display timeline differs; regenerate from source')
        return html
    def once(old,new):
        nonlocal html
        if html.count(old)!=1:
            raise ValueError(f'display anchor count != 1: {old[:60]}')
        html=html.replace(old,new,1)
    once('<script>',f'<script id="{MARKER}" type="application/json">{timeline}</script>\n<script>')
    helper='''
    const replayModeTimeline=JSON.parse(document.getElementById("task7-mode-timeline").textContent);
    function recordedMode(unitId,frame=currentFrame()) {
      const entries=replayModeTimeline[unitId]||[]; let lo=0,hi=entries.length;
      while(lo<hi){const mid=Math.floor((lo+hi)/2);if(entries[mid][0]<=Number(frame.time_s)+1e-8)lo=mid+1;else hi=mid;}
      return lo?entries[lo-1][1]:"unknown";
    }
    function updateModeLabel() {
      const units=unitList().filter(u=>u.side==="friendly"&&u.platform==="uav");
      const labels={astar:"A*航点跟踪",potential_field:"人工势场追击",unknown:"模式未记录"};
      const chip=document.getElementById("current-guidance-mode");
      chip.textContent="当前模式："+units.map(u=>labels[recordedMode(u.unit_id)]).join("、");
      if(units.length===1)chip.style.color=unitColor(units[0]);
    }
'''
    once('    function unitColor(unit) {',helper+'    function unitColor(unit) { if(unit.side==="friendly"&&unit.platform==="uav"){const mode=recordedMode(unit.unit_id);return mode==="astar"?"#60a5fa":mode==="potential_field"?"#22c55e":"#94a3b8";}')
    once('function routeFor(unitId, frame = currentFrame()) {','function routeFor(unitId, frame = currentFrame()) { if(recordedMode(unitId,frame)==="potential_field")return null;')
    once('function render() { updateAudit();','function render() { updateModeLabel();updateAudit();')
    once('<span id="time-label"','<span id="current-guidance-mode" class="status-chip" aria-live="polite">当前模式：读取中</span><span id="time-label"')
    once('<i class="swatch" style="background:#60a5fa"></i>我方 UAV 打击兵',
         '<i class="swatch" style="background:#60a5fa"></i>我方 UAV：A*航点跟踪</div><div class="legend-row"><i class="swatch" style="background:#22c55e"></i>我方 UAV：人工势场追击')
    return html


def update_replay(output):
    output=Path(output)
    path=output/'chapter4_replay.html'
    html=path.read_text(encoding='utf-8')
    records=json.loads((output/'cross_medium_controls.json').read_text(encoding='utf-8'))
    updated=transform(html,records)
    pattern=r'<script id="task7-replay-data"[^>]*>(.*?)</script>'
    before=re.search(pattern,html,re.S)[1]
    after=re.search(pattern,updated,re.S)[1]
    if before!=after:
        raise AssertionError('raw replay payload changed')
    if updated!=html:
        backup=output/'chapter4_replay.before_mode_display.html'
        if not backup.exists():
            backup.write_bytes(path.read_bytes())
        path.write_text(updated,encoding='utf-8')
    manifest_path=output/'manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['sha256']['chapter4_replay.html']=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return dict(payload_sha256=hashlib.sha256(before.encode('utf-8')).hexdigest(),timeline=mode_timeline(records))


if __name__=='__main__':
    import sys
    print(json.dumps(update_replay(sys.argv[1]),ensure_ascii=False))
