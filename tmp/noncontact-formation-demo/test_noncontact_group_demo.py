from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


DEMO_DIR = Path(__file__).resolve().parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

import build_noncontact_group_demo as demo


class _IdCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del tag
        attributes = dict(attrs)
        identifier = attributes.get("id")
        if identifier:
            self.ids.add(identifier)


class NoncontactGroupDemoTests(unittest.TestCase):
    def test_payload_has_five_objects_and_full_five_minute_timeline(self) -> None:
        payload = demo.build_payload()

        self.assertEqual(payload["contract"]["mode"], "noncontact_reference_tracking")
        self.assertEqual(payload["duration_s"], 300.0)
        self.assertEqual(payload["dt_s"], 0.5)
        self.assertEqual(len(payload["frames"]), 601)
        self.assertEqual(payload["frames"][0]["time_s"], 0.0)
        self.assertEqual(payload["frames"][-1]["time_s"], 300.0)
        self.assertEqual(
            {unit["unit_id"] for unit in payload["frames"][0]["units"]},
            {"LEADER", "FOLLOW-1", "FOLLOW-2", "FOLLOW-3", "MOVING-REF"},
        )
        self.assertTrue(
            all(len(frame["units"]) == 5 for frame in payload["frames"]),
            "任何一帧缺少对象都会重现手机预览只有一帧或对象消失的问题",
        )

    def test_trajectory_stays_noncontact_and_followers_remain_with_leader(self) -> None:
        payload = demo.build_payload()
        leader_reference_distances: list[float] = []
        follower_distances: list[float] = []

        for frame in payload["frames"]:
            units = {unit["unit_id"]: unit for unit in frame["units"]}
            leader_reference_distances.append(
                demo.distance(units["LEADER"]["position_m"], units["MOVING-REF"]["position_m"])
            )
            for follower_id in ("FOLLOW-1", "FOLLOW-2", "FOLLOW-3"):
                follower_distances.append(
                    demo.distance(units["LEADER"]["position_m"], units[follower_id]["position_m"])
                )

        self.assertGreaterEqual(min(leader_reference_distances), 180.0)
        self.assertLessEqual(max(leader_reference_distances), 260.0)
        self.assertGreaterEqual(min(follower_distances), 50.0)
        self.assertLessEqual(max(follower_distances), 110.0)
        self.assertEqual(payload["events"], [])

    def test_leader_has_real_projection_and_lookahead_records(self) -> None:
        payload = demo.build_payload()
        records = payload["guidance_records"]

        self.assertEqual(len(records), len(payload["frames"]))
        self.assertTrue(all(record["unit_id"] == "LEADER" for record in records))
        self.assertTrue(all(record["projection_point_m"] is not None for record in records))
        self.assertTrue(all(record["lookahead_point_m"] is not None for record in records))
        self.assertLess(max(record["cross_track_distance_m"] for record in records), 8.0)
        realized = [record["realized_lookahead_m"] for record in records[:-20]]
        self.assertGreater(min(realized), 95.0)
        self.assertLessEqual(max(realized), 100.000001)

    def test_rendered_page_exposes_controls_and_embeds_complete_payload(self) -> None:
        payload = demo.build_payload()
        html = demo.render_html(payload)
        parser = _IdCollector()
        parser.feed(html)

        self.assertTrue(
            {
                "play-pause",
                "playback-rate",
                "timeline",
                "time-label",
                "unit-select",
                "toggle-waypoint",
                "toggle-projection",
                "toggle-lookahead",
                "scene-3d",
                "view-xy",
                "view-xz",
                "motion-chart",
                "noncontact-demo-data",
            }.issubset(parser.ids)
        )
        match = re.search(
            r'<script id="noncontact-demo-data" type="application/json">(.*?)</script>',
            html,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        embedded = json.loads(match.group(1))
        self.assertEqual(len(embedded["frames"]), 601)
        self.assertEqual(embedded["contract"]["minimum_standoff_m"], 180.0)

    def test_page_javascript_is_valid_and_writer_preserves_output(self) -> None:
        payload = demo.build_payload()
        with tempfile.TemporaryDirectory(dir=DEMO_DIR) as temporary:
            output = Path(temporary) / "demo.html"
            result = demo.write_demo(output)
            self.assertEqual(result, output.resolve())
            html = output.read_text(encoding="utf-8")
            scripts = re.findall(r"<script(?: [^>]*)?>(.*?)</script>", html, re.DOTALL)
            executable = [script for script in scripts if "const data =" in script]
            self.assertEqual(len(executable), 1)
            js_path = Path(temporary) / "page.js"
            js_path.write_text(executable[0], encoding="utf-8")
            checked = subprocess.run(
                ["node", "--check", str(js_path)],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(checked.returncode, 0, checked.stderr)


if __name__ == "__main__":
    unittest.main()
