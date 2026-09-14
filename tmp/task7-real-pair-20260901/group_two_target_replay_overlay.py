"""Task 1 双目标回放的独立证据覆盖层。

底图、三视图、时间轴、P/Q 控件和运动参数图继续由现有回放工具生成；本
模块只负责把双目标当前任务和真实重分配时间追加到副本，并在写出前后
校验源 replay payload、DOM id 和 manifest。
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Sequence

import group_replay_overlay


_PAYLOAD_RE = re.compile(
    r'(<script\b[^>]*\bid=["\']task7-replay-data["\'][^>]*>)(.*?)(</script>)',
    re.IGNORECASE | re.DOTALL,
)
_ID_RE = re.compile(
    r'''\bid\s*=\s*(?:(['"])(.*?)\1|([^\s"'=<>`]+))''',
    re.IGNORECASE | re.DOTALL,
)
_VALID_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")


def _payload_markup(html: str) -> str:
    matches = list(_PAYLOAD_RE.finditer(html))
    if len(matches) != 1:
        raise ValueError(f"expected one task7-replay-data script, found {len(matches)}")
    return matches[0].group(2)


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"双目标回放注入点异常: {label} count={count}")
    return text.replace(old, new, 1)


def validate_dom_ids(html: str) -> dict[str, Any]:
    """校验输出 HTML 中的 id 既合法又唯一。"""

    ids = [
        match.group(2) if match.group(1) is not None else match.group(3)
        for match in _ID_RE.finditer(str(html))
    ]
    counts = Counter(ids)
    duplicates = sorted(identifier for identifier, count in counts.items() if count > 1)
    invalid = sorted(identifier for identifier in ids if not _VALID_ID_RE.fullmatch(identifier))
    if duplicates or invalid:
        details = []
        if duplicates:
            details.append(f"duplicate={duplicates}")
        if invalid:
            details.append(f"invalid={invalid}")
        raise ValueError("HTML DOM id 校验失败: " + "; ".join(details))
    return {"valid": True, "ids": ids, "duplicates": [], "invalid_ids": []}


def validate_manifest(manifest: dict[str, Any], root: Path) -> dict[str, Any]:
    """逐文件验证本任务 manifest 的 SHA-256，不接受占位或错误哈希。"""

    if not isinstance(manifest, dict):
        raise ValueError("manifest must be an object")
    files = manifest.get("files")
    hashes = manifest.get("sha256")
    if not isinstance(files, list) or not files or not isinstance(hashes, dict):
        raise ValueError("manifest files/sha256 are required")
    root = Path(root).resolve()
    checked: dict[str, str] = {}
    for raw_name in files:
        if not isinstance(raw_name, str) or not raw_name or Path(raw_name).name != raw_name:
            raise ValueError(f"manifest file name is invalid: {raw_name!r}")
        expected = hashes.get(raw_name)
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
            raise ValueError(f"manifest hash is invalid: {raw_name!r}")
        path = root / raw_name
        if not path.is_file():
            raise ValueError(f"manifest file is missing: {path}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual.lower() != expected.lower():
            raise ValueError(f"manifest hash mismatch: {raw_name!r}")
        checked[raw_name] = actual
    return {"valid": True, "checked_files": checked}


def build_q_replay(
    source_path: Path,
    output_path: Path,
    records: Sequence[dict[str, Any]],
    *,
    assignment_history: Sequence[dict[str, Any]] = (),
    reassignment_events: Sequence[dict[str, Any]] = (),
) -> Path:
    """从源回放生成双目标 Q 副本；源文件及其 payload 保持字节不变。"""

    source = Path(source_path).resolve()
    output = Path(output_path).resolve()
    if source == output:
        raise ValueError("双目标回放不得覆盖源文件")
    source_bytes = source.read_bytes()
    source_payload = _payload_markup(source.read_text(encoding="utf-8"))
    group_replay_overlay.build_q_replay(source, output, records)
    if source.read_bytes() != source_bytes:
        raise RuntimeError("双目标回放覆盖层改写了源文件")
    if _payload_markup(source.read_text(encoding="utf-8")) != source_payload:
        raise RuntimeError("双目标回放覆盖层改写了源 replay payload")
    add_current_target_evidence(
        output,
        assignment_history=assignment_history,
        reassignment_events=reassignment_events,
    )
    validate_dom_ids(output.read_text(encoding="utf-8"))
    return output


def enhance_group_display(html_path: Path) -> Path:
    """沿用正式组投影增强，并确认双目标 payload 保持不变。"""

    path = Path(html_path)
    payload_before = _payload_markup(path.read_text(encoding="utf-8"))
    result = group_replay_overlay.enhance_group_display(path)
    if _payload_markup(path.read_text(encoding="utf-8")) != payload_before:
        raise RuntimeError("组投影显示增强不得改写 replay payload")
    validate_dom_ids(path.read_text(encoding="utf-8"))
    return Path(result)


def filter_motion_chart_to_selected_unit(html_path: Path) -> Path:
    """沿用逐单位运动参数图，但不改写任务 replay payload。"""

    path = Path(html_path)
    before = _payload_markup(path.read_text(encoding="utf-8"))
    group_replay_overlay.filter_motion_chart_to_selected_unit(path)
    after = _payload_markup(path.read_text(encoding="utf-8"))
    if before != after:
        raise RuntimeError("运动参数图筛选不得改写 replay payload")
    return path


def add_current_target_evidence(
    html_path: Path,
    *,
    assignment_history: Sequence[dict[str, Any]],
    reassignment_events: Sequence[dict[str, Any]],
) -> Path:
    """在最终三视图副本中显示当前目标和实际重分配时间。"""

    path = Path(html_path)
    html = path.read_text(encoding="utf-8")
    payload_before = _payload_markup(html)
    if 'id="two-target-audit-data"' in html:
        raise RuntimeError("双目标当前任务审计已经注入")

    audit = {
        "target_ids": ["EUAV-T1", "EUAV-T2"],
        "group_id": "FUAV-G2",
        "assignment_history": [dict(item) for item in assignment_history],
        "reassignment_events": [dict(item) for item in reassignment_events],
    }
    audit_json = json.dumps(audit, ensure_ascii=False, separators=(",", ":"))
    panel = r'''
    <section id="two-target-audit-panel" class="panel two-target-audit-panel" aria-label="双目标任务审计">
      <div class="panel-head"><h2>双目标任务审计</h2><span class="small">读取公开 task7-replay-data 与 timeline.value</span></div>
      <div class="two-target-audit-readout">
        <span id="two-target-current-target" class="status-chip">当前目标：读取中</span>
        <span id="two-target-reassignment-time" class="status-chip">真实重分配时间：未发生</span>
      </div>
    </section>
'''
    css = r'''
    .two-target-audit-panel { margin-top:14px; }
    .two-target-audit-readout { display:flex; flex-wrap:wrap; gap:8px; padding:10px 12px 12px; }
'''
    script = f'''
  <script id="two-target-audit-data" type="application/json">{audit_json}</script>
  <script id="two-target-audit-runtime">
    (() => {{
      const audit = JSON.parse(document.getElementById("two-target-audit-data").textContent);
      const replayData = JSON.parse(document.getElementById("task7-replay-data").textContent);
      const currentTarget = document.getElementById("two-target-current-target");
      const reassignmentTime = document.getElementById("two-target-reassignment-time");
      const timeline = document.getElementById("timeline");
      function publicCurrentFrame() {{
        const frames = Array.isArray(replayData.frames) ? replayData.frames : [];
        if (!frames.length) return null;
        const rawIndex = Number(timeline && timeline.value);
        const index = Number.isFinite(rawIndex)
          ? Math.max(0, Math.min(frames.length - 1, Math.floor(rawIndex)))
          : 0;
        return frames[index] || frames[0];
      }}
      function updateTwoTargetEvidence() {{
        const frame = publicCurrentFrame();
        const assignments = frame && frame.assignments ? frame.assignments : {{}};
        const target = assignments.group_targets && assignments.group_targets["FUAV-G2"];
        currentTarget.textContent = `当前目标：${{target || "—"}}`;
        const events = Array.isArray(audit.reassignment_events) ? audit.reassignment_events : [];
        const first = events.length ? events[0] : null;
        reassignmentTime.textContent = first
          ? `真实重分配时间：t=${{Number(first.time_s).toFixed(1)}} s（${{first.from_target}} → ${{first.to_target}}）`
          : "真实重分配时间：未发生";
      }}
      updateTwoTargetEvidence();
      if (timeline) timeline.addEventListener("input", updateTwoTargetEvidence);
      window.setInterval(updateTwoTargetEvidence, 200);
    }})();
  </script>
'''
    if "</style>" not in html:
        raise RuntimeError("双目标回放注入点异常: audit-style count=0")
    html = html.replace("</style>", css + "</style>", 1)
    html = _replace_once(html, "</body>", panel + script + "</body>", "audit-panel")
    if _payload_markup(html) != payload_before:
        raise RuntimeError("当前目标审计不得改写 replay payload")
    validate_dom_ids(html)
    path.write_text(html, encoding="utf-8")
    return path


__all__ = [
    "add_current_target_evidence",
    "build_q_replay",
    "enhance_group_display",
    "filter_motion_chart_to_selected_unit",
    "validate_dom_ids",
    "validate_manifest",
]
