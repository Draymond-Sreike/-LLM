"""第四章空海异构追逃仿真子系统。"""

from .artifacts import EventRecord, RouteRecord, RunTrace, StepRecord
from .events import RunResult

__all__ = (
    "CompletedRun",
    "EventRecord",
    "RouteRecord",
    "RunResult",
    "RunTrace",
    "SimulationEngine",
    "StepRecord",
    "run_chapter4",
)


def __getattr__(name: str):
    if name in {"CompletedRun", "SimulationEngine", "run_chapter4"}:
        from .run_chapter4 import CompletedRun, SimulationEngine, run_chapter4

        return {
            "CompletedRun": CompletedRun,
            "SimulationEngine": SimulationEngine,
            "run_chapter4": run_chapter4,
        }[name]
    raise AttributeError(name)
