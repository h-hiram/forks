from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Literal, Optional, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PlanValidationError(ValueError):
    """Raised when an AnalysisPlan is incompatible with a dataset schema."""


class ColumnSchemaLike(Protocol):
    @property
    def is_numeric(self) -> bool: ...

    @property
    def is_temporal(self) -> bool: ...

    @property
    def has_ambiguous_dates(self) -> bool: ...


class DatasetSchemaLike(Protocol):
    @property
    def columns(self) -> Mapping[str, ColumnSchemaLike]: ...


class SumMetric(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Literal["sum"]
    column: str = Field(min_length=1)


# Discriminated-union-ready alias; future milestones extend this with Avg/Count/Ratio.
MetricSpec = SumMetric


class DateRange(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    start: date
    end: date

    @model_validator(mode="after")
    def _validate_order(self) -> DateRange:
        if self.start > self.end:
            raise ValueError(f"DateRange start ({self.start}) must be <= end ({self.end})")
        return self


FilterOp = Literal["in", "not_in", "eq", "neq"]


class FilterSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    column: str = Field(min_length=1)
    op: FilterOp
    values: tuple[str, ...] = Field(min_length=1)
    testable: bool

    @model_validator(mode="after")
    def _validate_arity(self) -> FilterSpec:
        if self.op in ("eq", "neq") and len(self.values) != 1:
            raise ValueError(
                f"Filter op '{self.op}' requires exactly 1 value, got {len(self.values)}"
            )
        return self


class AnalysisPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: MetricSpec
    date_column: str = Field(min_length=1)
    before: DateRange
    after: DateRange
    group_by: Optional[str] = Field(default=None, min_length=1)
    id_column: Optional[str] = Field(default=None, min_length=1)
    filters: tuple[FilterSpec, ...] = Field(default_factory=tuple)

    @model_validator(mode="after")
    def _validate_periods(self) -> AnalysisPlan:
        if self.before.end >= self.after.start:
            raise ValueError(
                f"'before' period ({self.before.start}..{self.before.end}) must end "
                f"strictly before 'after' period starts ({self.after.start})"
            )
        return self


def validate_plan_against_schema(plan: AnalysisPlan, schema: DatasetSchemaLike) -> None:
    """Validate that all referenced columns exist, have compatible types,
    and only use features supported by the current engine milestone.
    """
    if plan.group_by is not None:
        raise PlanValidationError(
            "group_by is not yet supported in Milestone 1 (ungrouped sum + duplicates only)."
        )
    if plan.id_column is not None:
        raise PlanValidationError(
            "id_column is not yet supported in Milestone 1 (ungrouped sum + duplicates only)."
        )

    cols = schema.columns
    referenced: list[tuple[str, str]] = [
        ("metric.column", plan.metric.column),
        ("date_column", plan.date_column),
    ]
    for idx, flt in enumerate(plan.filters):
        referenced.append((f"filters[{idx}].column", flt.column))

    missing = [f"{field}='{col}'" for field, col in referenced if col not in cols]
    if missing:
        available = sorted(cols.keys())
        raise PlanValidationError(
            f"Unknown column(s) in plan: {', '.join(missing)}. Available columns: {available}"
        )

    if not cols[plan.metric.column].is_numeric:
        raise PlanValidationError(
            f"Metric column '{plan.metric.column}' must be numeric"
        )

    if not cols[plan.date_column].is_temporal:
        raise PlanValidationError(
            f"Date column '{plan.date_column}' must be a DATE or TIMESTAMP column"
        )

    if cols[plan.date_column].has_ambiguous_dates:
        raise PlanValidationError(
            f"Date column '{plan.date_column}' contains ambiguous slash dates "
            f"(e.g. '03/04/2026' could be MM/DD/YYYY or DD/MM/YYYY); use ISO YYYY-MM-DD."
        )
