from __future__ import annotations

from html.parser import HTMLParser
import hashlib
import importlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


EXPERIMENT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = EXPERIMENT_ROOT.parents[1]
for path in (EXPERIMENT_ROOT, WORKSPACE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


EXPECTED_IDS = {
    "FUAV-G2-SC",
    "FUAV-G2-ST1",
    "FUAV-G2-ST2",
    "FUAV-G2-ST3",
    "EUAV-T1",
}


class _Ids(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.counts: dict[str, int] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del tag
        identifier = dict(attrs).get("id")
        if identifier:
            self.ids.add(identifier)
            self.counts[identifier] = self.counts.get(identifier, 0) + 1


def _json_script(html: str, script_id: str):
    match = re.search(
        rf'<script id="{re.escape(script_id)}" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    if match is None:
        raise AssertionError(f"缺少 JSON 脚本 {script_id}")
    return json.loads(match.group(1))


class GroupReplayOverlayTests(unittest.TestCase):
    def test_short_run_writes_formal_map_group_controls_and_auditable_artifacts(self) -> None:
        """若又退化成无正式地图的独立演示，或漏掉单位筛选，本测试必须失败。"""

        module = importlib.import_module("run_los_lookahead_control_group")
        self.assertTrue(hasattr(module, "run_experiment"), "单组入口尚未提供可运行的产物链")
        with tempfile.TemporaryDirectory(dir=EXPERIMENT_ROOT) as temp_dir:
            summary = module.run_experiment(duration_s=0.3, output_parent=Path(temp_dir))
            output_dir = Path(summary["output_dir"])
            replay_path = Path(summary["replay_html"])
            html = replay_path.read_text(encoding="utf-8")

            self.assertEqual(
                (output_dir / ".gitattributes").read_bytes(),
                b"* -text\n",
            )

            parser = _Ids()
            parser.feed(html)
            self.assertTrue(
                {
                    "scene-3d",
                    "view-xy",
                    "view-xz",
                    "unit-select",
                    "toggle-current-waypoint",
                    "toggle-projection-point",
                    "toggle-lookahead-point",
                    "speed-chart",
                    "motion-parameter-controls",
                    "motion-unit-select",
                    "task7-motion-series",
                    "group-q-control-records",
                    "fixed-toolbar-style",
                    "fixed-toolbar-layout",
                    "current-guidance-mode",
                    "reset-xy-camera",
                    "reset-xz-camera",
                }.issubset(parser.ids)
            )
            self.assertEqual(
                {identifier: count for identifier, count in parser.counts.items() if count != 1},
                {},
                "最终单组回放中的 DOM id 必须唯一",
            )

            payload = _json_script(html, "task7-replay-data")
            base_payload = _json_script(
                (output_dir / "chapter4_replay.html").read_text(encoding="utf-8"),
                "task7-replay-data",
            )
            self.assertEqual(payload, base_payload, "显示层不得改写仿真回放数据")
            self.assertEqual(payload["map_bounds_m"], [[0.0, 3000.0], [0.0, 3000.0], [-200.0, 300.0]])
            self.assertEqual(len(payload["obstacles"]), 8)
            self.assertTrue(payload["frames"])
            self.assertTrue(
                all({unit["unit_id"] for unit in frame["units"]} == EXPECTED_IDS for frame in payload["frames"])
            )
            controls = _json_script(html, "group-q-control-records")
            self.assertEqual(len(controls), 12)
            self.assertEqual({record["unit_id"] for record in controls}, EXPECTED_IDS - {"EUAV-T1"})
            self.assertTrue(all("planning_mode" in record for record in controls))

            pq_select = re.search(r'<select id="unit-select".*?</select>', html, re.DOTALL)
            motion_select = re.search(r'<select id="motion-unit-select".*?</select>', html, re.DOTALL)
            self.assertIsNotNone(pq_select)
            self.assertIsNotNone(motion_select)
            self.assertNotIn("EUAV-T1", pq_select.group(0))
            self.assertIn("EUAV-T1", motion_select.group(0))
            self.assertNotIn('String(series.unit_id||"")===groupSelectedFriendlyId()', html)

            report = json.loads(
                (output_dir / "los_lookahead_group_report.json").read_text(encoding="utf-8")
            )
            self.assertEqual(report["experiment"], "single_group_vs_frozen_enemy_pursuit")
            self.assertEqual(report["runtime_unit_ids"], sorted(EXPECTED_IDS))
            self.assertEqual(report["target_contract"]["target_id"], "EUAV-T1")
            self.assertEqual(report["target_contract"]["behavior"], "frozen_one_to_one_enemy_escape")
            self.assertEqual(report["control_contract"]["lookahead_distance_m"], 100.0)
            self.assertEqual(report["control_contract"]["contact_distance_m"], 5.0)
            self.assertNotIn("noncontact", json.dumps(report, ensure_ascii=False).lower())

            manifest = json.loads(
                (output_dir / "los_lookahead_group_manifest.json").read_text(encoding="utf-8")
            )
            for name in manifest["files"]:
                path = output_dir / name
                self.assertTrue(path.is_file(), name)
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), manifest["sha256"][name])

            scripts = re.findall(r"<script(?![^>]*application/json)[^>]*>(.*?)</script>", html, re.DOTALL)
            check_path = output_dir / "__group_replay_syntax_check.cjs"
            check_path.write_text("\n".join(scripts), encoding="utf-8")
            checked = subprocess.run(
                ["node", "--check", str(check_path)],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            check_path.unlink()
            self.assertEqual(checked.returncode, 0, checked.stderr)

            for qa_name in ("qa_fixed_toolbar.cjs", "qa_group_projection_controls.cjs"):
                qa = subprocess.run(
                    ["node", str(EXPERIMENT_ROOT / qa_name), str(replay_path)],
                    check=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                )
                self.assertEqual(qa.returncode, 0, qa.stdout + qa.stderr)

        self.assertEqual(summary["record_count"], 12)
        self.assertEqual(summary["termination"], "timeout")


if __name__ == "__main__":
    unittest.main(verbosity=2)
