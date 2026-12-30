from __future__ import annotations

import importlib.metadata
import platform
from decimal import Decimal
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict

from forks import __version__ as FORKS_VERSION
from forks.engine.loader import compute_file_sha256
from forks.engine.plan import AnalysisPlan
from forks.engine.verdict import Verdict, VerdictConfig


class VersionsInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    forks: str
    python: str
    duckdb: str
    pydantic: str
    sqlglot: str


class QueryExecutionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sql: str
    params: tuple[str, ...]
    before_rows: int
    after_rows: int
    before_value: Optional[Decimal]
    after_value: Optional[Decimal]
    pct_change: Optional[Decimal]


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
    plan: AnalysisPlan
    baseline: QueryExecutionRecord
    forks: tuple[ForkRecord, ...]
    verdict: Verdict
    verdict_reason: str

    def to_json(self, *, indent: int = 2) -> str:
        return self.model_dump_json(indent=indent)

    def write_json(self, path: Path) -> None:
        path.write_text(self.to_json() + "\n", encoding="utf-8")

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
    if replayed.baseline != original.baseline:
        mismatches.append("Baseline execution record differed on replay.")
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
