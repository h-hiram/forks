from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional, Union

from sqlglot import exp

from forks.engine.loader import MONEY_DECIMAL_TYPE
from forks.engine.plan import AnalysisPlan, DateRange, FilterSpec

SqlParam = Union[str, date]


@dataclass(frozen=True)
class CompiledQuery:
    sql: str
    params: tuple[SqlParam, ...]


def _build_date_condition(
    date_column: str,
    period: DateRange,
    params: list[SqlParam],
    *,
    utc_offset_minutes: Optional[int] = None,
) -> exp.Condition:
    col_expr: exp.Expression = exp.column(date_column, quoted=True)
    if utc_offset_minutes is not None and utc_offset_minutes != 0:
        # Convert TIMESTAMPTZ to UTC naive timestamp, then shift by the dataset's uniform
        # fixed offset so local calendar dates at month boundaries are preserved.
        utc_naive = exp.AtTimeZone(
            this=col_expr,
            zone=exp.Literal.string("UTC"),
        )
        shifted = exp.Add(
            this=exp.Paren(this=utc_naive),
            expression=exp.Interval(
                this=exp.Literal.number(utc_offset_minutes),
                unit=exp.Var(this="MINUTE"),
            ),
        )
        date_expr = exp.Cast(this=shifted, to=exp.DataType.build("DATE"))
    else:
        date_expr = exp.Cast(this=col_expr, to=exp.DataType.build("DATE"))

    gte = exp.GTE(this=date_expr, expression=exp.Placeholder())
    lte = exp.LTE(this=date_expr.copy(), expression=exp.Placeholder())
    params.append(period.start)
    params.append(period.end)
    return exp.and_(gte, lte)


def _build_filter_condition(flt: FilterSpec, params: list[SqlParam]) -> exp.Expression:
    col = exp.column(flt.column, quoted=True)
    if flt.op == "eq":
        params.append(flt.values[0])
        return exp.EQ(this=col, expression=exp.Placeholder())
    if flt.op == "neq":
        params.append(flt.values[0])
        # Preserve NULL rows when excluding a specific value (avoid SQL 3-valued logic trap).
        return exp.Paren(
            this=exp.or_(
                exp.Is(this=col, expression=exp.Null()),
                exp.NEQ(this=col.copy(), expression=exp.Placeholder()),
            )
        )
    if flt.op == "in":
        placeholders = [exp.Placeholder() for _ in flt.values]
        params.extend(flt.values)
        return exp.In(this=col, expressions=placeholders)
    if flt.op == "not_in":
        placeholders = [exp.Placeholder() for _ in flt.values]
        params.extend(flt.values)
        # Preserve NULL rows when excluding a list of values (e.g. status not_in refunded).
        return exp.Paren(
            this=exp.or_(
                exp.Is(this=col, expression=exp.Null()),
                exp.Not(this=exp.In(this=col.copy(), expressions=placeholders)),
            )
        )
    raise ValueError(f"Unsupported filter op: {flt.op}")


def compile_sum_comparison(
    plan: AnalysisPlan,
    *,
    deduplicate: bool = False,
    utc_offset_minutes: Optional[int] = None,
) -> CompiledQuery:
    """Compile a validated AnalysisPlan (sum, before/after) into a DuckDB SQL AST.

    Uses sqlglot ASTs with quoted identifiers and positional `?` placeholders exclusively.
    Counts non-null metric observations for `before_rows` / `after_rows` so NULL metric
    rows cannot bypass `min_rows`.
    """
    params: list[SqlParam] = []
    metric_col = exp.column(plan.metric.column, quoted=True)
    metric_decimal = exp.Cast(
        this=metric_col.copy(),
        to=exp.DataType.build(MONEY_DECIMAL_TYPE),
    )

    before_cond = _build_date_condition(
        plan.date_column, plan.before, params, utc_offset_minutes=utc_offset_minutes
    )
    before_count_expr = exp.Filter(
        this=exp.Count(this=metric_col.copy()),
        expression=exp.Where(this=before_cond),
    ).as_("before_rows")

    before_sum_cond = _build_date_condition(
        plan.date_column, plan.before, params, utc_offset_minutes=utc_offset_minutes
    )
    before_sum_expr = exp.Filter(
        this=exp.Sum(this=metric_decimal),
        expression=exp.Where(this=before_sum_cond),
    ).as_("before_value")

    after_cond = _build_date_condition(
        plan.date_column, plan.after, params, utc_offset_minutes=utc_offset_minutes
    )
    after_count_expr = exp.Filter(
        this=exp.Count(this=metric_col.copy()),
        expression=exp.Where(this=after_cond),
    ).as_("after_rows")

    after_sum_cond = _build_date_condition(
        plan.date_column, plan.after, params, utc_offset_minutes=utc_offset_minutes
    )
    after_sum_expr = exp.Filter(
        this=exp.Sum(this=metric_decimal.copy()),
        expression=exp.Where(this=after_sum_cond),
    ).as_("after_value")

    data_table = exp.Table(this=exp.to_identifier("data", quoted=True))
    if deduplicate:
        dedup_subquery = (
            exp.select(exp.Star())
            .distinct()
            .from_(data_table)
            .subquery(alias=exp.to_identifier("src", quoted=True))
        )
        source: exp.Expression = dedup_subquery
    else:
        source = data_table

    query = exp.select(
        before_count_expr,
        before_sum_expr,
        after_count_expr,
        after_sum_expr,
    ).from_(source)

    for flt in plan.filters:
        query = query.where(_build_filter_condition(flt, params))

    sql = query.sql(dialect="duckdb")
    return CompiledQuery(sql=sql, params=tuple(params))
