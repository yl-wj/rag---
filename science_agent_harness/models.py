"""Structured result models and multi-layer root-cause taxonomy for Science Agent Harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

FAILURE_LAYERS = (
    "storage",
    "retrieval",
    "graph_mars",
    "multimodal_gate",
    "citation_audit",
    "api_contract",
    "regression",
    "harness",
)


@dataclass
class CheckResult:
    name: str
    passed: bool
    layer: str
    expected: Any = None
    actual: Any = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskResult:
    task_id: str
    suite: str
    domain: str
    title: str
    passed: bool
    elapsed_ms: float
    checks: list[CheckResult] = field(default_factory=list)
    first_failure_layer: str | None = None
    first_failure_detail: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_checks(
        cls,
        task_id: str,
        suite: str,
        domain: str,
        title: str,
        elapsed_ms: float,
        checks: list[CheckResult],
        metrics: dict[str, Any] | None = None,
    ) -> "TaskResult":
        failed = next((c for c in checks if not c.passed), None)
        return cls(
            task_id=task_id,
            suite=suite,
            domain=domain,
            title=title,
            passed=failed is None and bool(checks),
            elapsed_ms=round(elapsed_ms, 2),
            checks=checks,
            first_failure_layer=failed.layer if failed else None,
            first_failure_detail=f"{failed.name}: {failed.detail or f'expected={failed.expected}, actual={failed.actual}'}"
            if failed
            else "",
            metrics=metrics or {},
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["checks"] = [c.to_dict() for c in self.checks]
        return d


@dataclass
class SuiteResult:
    suite: str
    description: str
    tasks: list[TaskResult] = field(default_factory=list)
    elapsed_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.tasks)

    @property
    def passed(self) -> int:
        return sum(1 for t in self.tasks if t.passed)

    @property
    def pass_rate(self) -> float:
        return round(self.passed / self.total, 4) if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "description": self.description,
            "total": self.total,
            "passed": self.passed,
            "pass_rate": self.pass_rate,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "extra": self.extra,
            "tasks": [t.to_dict() for t in self.tasks],
        }
