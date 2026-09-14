"""40–50 m 普通圆柱软斥力平滑衰减的独立跨介质实验入口。"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

from chapter4_simulation.artifacts import _jsonable
import run_cross_medium_handoff_pair as baseline_runner
import run_no_cylinder_escape_pair as baseline
from run_direct_waypoint_pair import DirectWaypointPairEngine
from run_soft_repulsion_50m_pair import smooth_soft_repulsion_50m_scope


EXPERIMENT_ROOT = Path(__file__).resolve().parent
OUTPUT_PARENT = EXPERIMENT_ROOT / "smooth_cross_medium_handoff_runs"
ordinary_soft_repulsion_scope = smooth_soft_repulsion_50m_scope
SMOOTH_RULE = (
    "original at clearance<=40m; cubic smoothstep fade at "
    "40m<clearance<50m; zero at clearance>=50m"
)


def run_experiment(
    *,
    duration_s: float = 180.0,
    output_parent: Path = OUTPUT_PARENT,
) -> dict[str, object]:
    """运行一个新目录，并返回可供测试和命令行使用的最小摘要。"""

    run_root = Path(output_parent) / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    config = baseline.build_fast_angular_pair_config(duration_s=float(duration_s))
    with (
        ordinary_soft_repulsion_scope(),
        baseline.no_forward_probe_scope(),
        baseline.no_cylinder_escape_scope(),
        baseline.bounded_pair_safety_scope(),
    ):
        engine = DirectWaypointPairEngine(config, run_root, mode_handoff=True)
        completed = engine.run()

    output_dir = Path(completed.output_dir)
    records = engine.direct_control_records
    (output_dir / "cross_medium_controls.json").write_text(
        json.dumps(_jsonable(records), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    exit_code = baseline_runner.summarize(output_dir, records, config)

    report_path = output_dir / "cross_medium_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["ordinary_soft_repulsion"] = {
        "fade_start_m": 40.0,
        "cutoff_m": 50.0,
        "rule": SMOOTH_RULE,
        "legacy_hard_cutoff_scope_modified": False,
        "baseline_entry_modified": False,
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "exit_code": int(exit_code),
        "output_dir": str(output_dir.resolve()),
        "record_count": len(records),
        "termination": report["result"]["termination"],
    }


def main() -> int:
    return int(run_experiment()["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
