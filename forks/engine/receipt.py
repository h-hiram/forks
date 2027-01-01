from __future__ import annotations

import importlib.metadata
import os
import platform
import tempfile
from decimal import Decimal
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from forks import __version__ as FORKS_VERSION
from forks.engine.loader import compute_file_sha256
from forks.engine.plan import AnalysisPlan
from forks.engine.root_cause import RootCauseSummary
from forks.engine.verdict import Verdict, VerdictConfig


class VersionsInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    forks: str
    python: str
    duckdb: str
    pydantic: str
    sqlglot: str


class GroupBreakdownRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    group: str
    before_rows: int
    after_rows: int
    before_value: Optional[Decimal]
    after_value: Optional[Decimal]
    pct_change: Optional[Decimal]


class QueryExecutionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sql: str
    params: tuple[str, ...]
    before_rows: int
    after_rows: int
    before_value: Optional[Decimal]
    after_value: Optional[Decimal]
    pct_change: Optional[Decimal]
    group_sql: Optional[str] = None
    group_params: tuple[str, ...] = Field(default_factory=tuple)
    groups: tuple[GroupBreakdownRecord, ...] = Field(default_factory=tuple)


class ForkRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rule: str
    applied: bool
    execution: Optional[QueryExecutionRecord]
    pp_diff: Optional[Decimal]
    triggered_depends: bool
    reason: str


class AnalyticalChoices(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    exclusion_null_handling: Literal["keep_nulls"] = "keep_nulls"
    blank_group_handling: Literal["label_unknown"] = "label_unknown"
    timezone: str = "UTC"
    negative_baseline_formula: Literal["(after - before) / abs(before) * 100"] = (
        "(after - before) / abs(before) * 100"
    )


class Receipt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    versions: VersionsInfo
    dataset_filename: str
    dataset_sha256: str
    thresholds: VerdictConfig
    analytical_choices: AnalyticalChoices
    applied_definitions: tuple[str, ...] = Field(default_factory=tuple)
    plan: AnalysisPlan
    baseline: QueryExecutionRecord
    root_cause: Optional[RootCauseSummary] = None
    forks: tuple[ForkRecord, ...]
    verdict: Verdict
    verdict_reason: str

    def to_json(self, *, indent: int = 2) -> str:
        return self.model_dump_json(indent=indent)

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_json() + "\n"
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".forks_receipt_")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    @classmethod
    def read_json(cls, path: Path) -> Receipt:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


class ReplayResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    matched: bool
    sha256_matched: bool
    mismatches: tuple[str, ...]
    replayed_receipt: Optional[Receipt]


def current_versions() -> VersionsInfo:
    return VersionsInfo(
        forks=FORKS_VERSION,
        python=platform.python_version(),
        duckdb=importlib.metadata.version("duckdb"),
        pydantic=importlib.metadata.version("pydantic"),
        sqlglot=importlib.metadata.version("sqlglot"),
    )


def replay_receipt(receipt_path: Path, csv_path: Path) -> ReplayResult:
    """Verify dataset SHA-256 and re-execute the receipt's plan and thresholds."""
    from forks.engine.forks import run_analysis

    original = Receipt.read_json(receipt_path)
    actual_sha256 = compute_file_sha256(csv_path.resolve())
    if actual_sha256 != original.dataset_sha256:
        return ReplayResult(
            matched=False,
            sha256_matched=False,
            mismatches=(
                f"Dataset SHA-256 mismatch: expected {original.dataset_sha256}, "
                f"got {actual_sha256}",
            ),
            replayed_receipt=None,
        )

    replayed = run_analysis(csv_path=csv_path, plan=original.plan, config=original.thresholds)
    if replayed.dataset_sha256 != original.dataset_sha256:
        return ReplayResult(
            matched=False,
            sha256_matched=False,
            mismatches=(
                f"Dataset SHA-256 changed during replay: expected {original.dataset_sha256}, "
                f"got {replayed.dataset_sha256}",
            ),
            replayed_receipt=None,
        )
    mismatches: list[str] = []

    if replayed.schema_version != original.schema_version:
        mismatches.append(
            f"Schema version differed on replay: expected {original.schema_version}, "
            f"got {replayed.schema_version}"
        )
    if replayed.analytical_choices != original.analytical_choices:
        mismatches.append("Analytical choices differed on replay.")
    # Verify every claimed locked_filter definition in original.applied_definitions
    # actually exists as a locked (testable=False) filter in original.plan.filters.
    for def_label in original.applied_definitions:
        if def_label.startswith("locked_filter:"):
            parts = def_label.split(":", 2)
            if len(parts) != 3 or not any(
                f.column == parts[1] and f.op == parts[2] and not f.testable
                for f in original.plan.filters
            ):
                mismatches.append(
                    f"Applied definition '{def_label}' is not backed by a locked filter in plan."
                )
        else:
            mismatches.append(f"Unrecognized applied definition label: '{def_label}'.")
    if replayed.baseline != original.baseline:
        mismatches.append("Baseline execution record differed on replay.")
    if replayed.root_cause != original.root_cause:
        mismatches.append("Root-cause summary differed on replay.")
    if replayed.forks != original.forks:
        mismatches.append("Fork execution records differed on replay.")
    if replayed.verdict != original.verdict:
        mismatches.append(
            f"Verdict differed on replay: expected {original.verdict.value}, "
            f"got {replayed.verdict.value}"
        )
    if replayed.verdict_reason != original.verdict_reason:
        mismatches.append("Verdict reason differed on replay.")

    return ReplayResult(
        matched=len(mismatches) == 0,
        sha256_matched=True,
        mismatches=tuple(mismatches),
        replayed_receipt=replayed,
    )
