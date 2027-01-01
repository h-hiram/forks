from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional, Union

from sqlglot import exp

from forks.engine.loader import MONEY_DECIMAL_TYPE
from forks.engine.plan import (
    AnalysisPlan,
    AvgMetric,
    CountMetric,
    DateRange,
    FilterSpec,
    RatioMetric,
    SumMetric,
)

SqlParam = Union[str, date]


@dataclass(frozen=True)
class QueryOptions:
    deduplicate: bool = False
    skip_filter_indices: frozenset[int] = frozenset()
    drop_blank_groups: bool = False
    count_unique_ids: bool = False
    ratio_row_average: bool = False


@dataclass(frozen=True)
class CompiledQuery:
    sql: str
    params: tuple[SqlParam, ...]


def _date_expr(date_column: str, utc_offset_minutes: Optional[int]) -> exp.Expr:
    col_expr: exp.Expr = exp.column(date_column, quoted=True)
    if utc_offset_minutes is not None and utc_offset_minutes != 0:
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
        return exp.Cast(this=shifted, to=exp.DataType.build("DATE"))
    return exp.Cast(this=col_expr, to=exp.DataType.build("DATE"))


def _build_date_condition(
    date_column: str,
    period: DateRange,
    params: list[SqlParam],
    *,
    utc_offset_minutes: Optional[int] = None,
) -> exp.Condition:
    d_expr = _date_expr(date_column, utc_offset_minutes)
    gte = exp.GTE(this=d_expr, expression=exp.Placeholder())
    lte = exp.LTE(this=d_expr.copy(), expression=exp.Placeholder())
    params.append(period.start)
    params.append(period.end)
    return exp.and_(gte, lte)


def _build_filter_condition(flt: FilterSpec, params: list[SqlParam]) -> exp.Expr:
    col = exp.column(flt.column, quoted=True)
    if flt.op == "eq":
        params.append(flt.values[0])
        return exp.EQ(this=col, expression=exp.Placeholder())
    if flt.op == "neq":
        params.append(flt.values[0])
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
        return exp.Paren(
            this=exp.or_(
                exp.Is(this=col, expression=exp.Null()),
                exp.Not(this=exp.In(this=col.copy(), expressions=placeholders)),
            )
        )
    raise ValueError(f"Unsupported filter op: {flt.op}")


def _trimmed_varchar(col_name: str) -> exp.Expr:
    return exp.Nullif(
        this=exp.Trim(
            this=exp.Cast(
                this=exp.column(col_name, quoted=True),
                to=exp.DataType.build("VARCHAR"),
            )
        ),
        expression=exp.Literal.string(""),
    )


def _group_label_expr(group_by: str) -> exp.Expr:
    return exp.Coalesce(
        this=_trimmed_varchar(group_by),
        expressions=[exp.Literal.string("Unknown")],
    )


def _base_source(deduplicate: bool) -> exp.Expr:
    data_table = exp.Table(this=exp.to_identifier("data", quoted=True))
    if deduplicate:
        return (
            exp.select(exp.Star())
            .distinct()
            .from_(data_table)
            .subquery(alias=exp.to_identifier("src", quoted=True))
        )
    return data_table


def _apply_filters(
    query: exp.Select,
    plan: AnalysisPlan,
    options: QueryOptions,
    params: list[SqlParam],
) -> exp.Select:
    for idx, flt in enumerate(plan.filters):
        if idx in options.skip_filter_indices:
            continue
        query = query.where(_build_filter_condition(flt, params))
    if options.drop_blank_groups and plan.group_by is not None:
        query = query.where(
            exp.Not(this=exp.Is(this=_trimmed_varchar(plan.group_by), expression=exp.Null()))
        )
    return query


def _decimal_cast(col_name: str) -> exp.Expr:
    return exp.Cast(
        this=exp.column(col_name, quoted=True),
        to=exp.DataType.build(MONEY_DECIMAL_TYPE),
    )


def _valid_metric_condition(plan: AnalysisPlan) -> Optional[exp.Expr]:
    """Return a WHERE predicate matching non-null metric rows for probes."""
    metric = plan.metric
    if isinstance(metric, (SumMetric, AvgMetric)):
        return exp.Not(
            this=exp.Is(this=exp.column(metric.column, quoted=True), expression=exp.Null())
        )
    if isinstance(metric, CountMetric):
        if metric.column is not None:
            return exp.Not(
                this=exp.Is(this=exp.column(metric.column, quoted=True), expression=exp.Null())
            )
        return None
    if isinstance(metric, RatioMetric):
        return exp.and_(
            exp.Not(
                this=exp.Is(this=exp.column(metric.numerator, quoted=True), expression=exp.Null())
            ),
            exp.Not(
                this=exp.Is(
                    this=exp.column(metric.denominator, quoted=True), expression=exp.Null()
                )
            ),
        )
    return None


def _build_avg_by_unique_id(
    plan: AnalysisPlan,
    options: QueryOptions,
    *,
    utc_offset_minutes: Optional[int],
    grouped: bool,
) -> CompiledQuery:
    """Compile per-unique-ID average: first SUM(metric_col) per (period, [group,] id_column),
    then return (before_rows, before_num, before_den, after_rows, after_num, after_den) so
    Python computes exact Decimal average = sum / count with zero floating-point drift.

    Uses positional GROUP BY (1, 2 [, 3]) so CSV columns named `_id`, `_grp`, or `_period`
    can never shadow SELECT aliases in DuckDB.
    """
    if not isinstance(plan.metric, AvgMetric) or plan.id_column is None:
        raise ValueError("_build_avg_by_unique_id requires AvgMetric and id_column.")

    params: list[SqlParam] = []
    before_cond = _build_date_condition(
        plan.date_column, plan.before, params, utc_offset_minutes=utc_offset_minutes
    )
    after_cond = _build_date_condition(
        plan.date_column, plan.after, params, utc_offset_minutes=utc_offset_minutes
    )
    period_case = (
        exp.Case()
        .when(before_cond, exp.Literal.string("before"))
        .when(after_cond, exp.Literal.string("after"))
        .as_("__forks_period__")
    )

    id_col = exp.column(plan.id_column, quoted=True)
    metric_col = exp.column(plan.metric.column, quoted=True)

    inner_selects: list[exp.Expr] = [
        period_case,
        id_col.as_("__forks_id__"),
        exp.Sum(this=_decimal_cast(plan.metric.column)).as_("__forks_id_total__"),
    ]
    group_positions: list[exp.Expr] = [exp.Literal.number(1), exp.Literal.number(2)]
    if grouped and plan.group_by is not None:
        inner_selects.insert(0, _group_label_expr(plan.group_by).as_("__forks_grp__"))
        group_positions = [
            exp.Literal.number(1),
            exp.Literal.number(2),
            exp.Literal.number(3),
        ]

    inner = exp.select(*inner_selects).from_(_base_source(options.deduplicate))
    inner = _apply_filters(inner, plan, options, params)
    inner = inner.where(exp.Not(this=exp.Is(this=id_col.copy(), expression=exp.Null())))
    inner = inner.where(exp.Not(this=exp.Is(this=metric_col.copy(), expression=exp.Null())))

    in_before = _build_date_condition(
        plan.date_column, plan.before, params, utc_offset_minutes=utc_offset_minutes
    )
    in_after = _build_date_condition(
        plan.date_column, plan.after, params, utc_offset_minutes=utc_offset_minutes
    )
    inner = inner.where(exp.Paren(this=exp.or_(in_before, in_after)))
    inner = inner.group_by(*group_positions)

    sub = inner.subquery(alias=exp.to_identifier("per_id", quoted=True))

    p_col = exp.column("__forks_period__", quoted=True)
    tot_col = exp.column("__forks_id_total__", quoted=True)
    is_before = exp.EQ(this=p_col, expression=exp.Literal.string("before"))
    is_after = exp.EQ(this=p_col.copy(), expression=exp.Literal.string("after"))

    outer_selects: list[exp.Expr] = [
        exp.Filter(this=exp.Count(this=tot_col), expression=exp.Where(this=is_before)).as_(
            "before_rows"
        ),
        exp.Filter(
            this=exp.Sum(this=tot_col.copy()), expression=exp.Where(this=is_before.copy())
        ).as_("before_num"),
        exp.Filter(
            this=exp.Count(this=tot_col.copy()), expression=exp.Where(this=is_before.copy())
        ).as_("before_den"),
        exp.Filter(
            this=exp.Count(this=tot_col.copy()), expression=exp.Where(this=is_after)
        ).as_("after_rows"),
        exp.Filter(
            this=exp.Sum(this=tot_col.copy()), expression=exp.Where(this=is_after.copy())
        ).as_("after_num"),
        exp.Filter(
            this=exp.Count(this=tot_col.copy()), expression=exp.Where(this=is_after.copy())
        ).as_("after_den"),
    ]

    if grouped and plan.group_by is not None:
        grp_col = exp.column("__forks_grp__", quoted=True)
        outer = (
            exp.select(grp_col.as_("group_label"), *outer_selects)
            .from_(sub)
            .group_by(grp_col.copy())
            .order_by(exp.Ordered(this=grp_col.copy(), desc=False))
        )
    else:
        outer = exp.select(*outer_selects).from_(sub)

    return CompiledQuery(sql=outer.sql(dialect="duckdb"), params=tuple(params))


def compile_metric_comparison(
    plan: AnalysisPlan,
    options: Optional[QueryOptions] = None,
    *,
    utc_offset_minutes: Optional[int] = None,
    grouped: bool = False,
) -> CompiledQuery:
    """Compile any validated AnalysisPlan (sum, avg, count, ratio) into a DuckDB SQL AST.

    Every compiled query returns 6 metric columns (plus `group_label` first when `grouped=True`):
      (before_rows, before_num, before_den, after_rows, after_num, after_den)
    so Python can compute exact Decimal values under a pinned local Decimal context.
    """
    opts = options if options is not None else QueryOptions()

    if isinstance(plan.metric, AvgMetric) and opts.count_unique_ids:
        return _build_avg_by_unique_id(
            plan, opts, utc_offset_minutes=utc_offset_minutes, grouped=grouped
        )

    params: list[SqlParam] = []
    selects: list[exp.Expr] = []

    if grouped and plan.group_by is not None:
        selects.append(_group_label_expr(plan.group_by).as_("group_label"))

    def _period_exprs(period: DateRange, prefix: str) -> list[exp.Expr]:
        metric = plan.metric
        if isinstance(metric, SumMetric):
            m_col = exp.column(metric.column, quoted=True)
            c1 = _build_date_condition(
                plan.date_column, period, params, utc_offset_minutes=utc_offset_minutes
            )
            c2 = _build_date_condition(
                plan.date_column, period, params, utc_offset_minutes=utc_offset_minutes
            )
            return [
                exp.Filter(this=exp.Count(this=m_col), expression=exp.Where(this=c1)).as_(
                    f"{prefix}_rows"
                ),
                exp.Filter(
                    this=exp.Sum(this=_decimal_cast(metric.column)),
                    expression=exp.Where(this=c2),
                ).as_(f"{prefix}_num"),
                exp.Literal.number(1).as_(f"{prefix}_den"),
            ]

        if isinstance(metric, AvgMetric):
            m_col = exp.column(metric.column, quoted=True)
            c1 = _build_date_condition(
                plan.date_column, period, params, utc_offset_minutes=utc_offset_minutes
            )
            c2 = _build_date_condition(
                plan.date_column, period, params, utc_offset_minutes=utc_offset_minutes
            )
            c3 = _build_date_condition(
                plan.date_column, period, params, utc_offset_minutes=utc_offset_minutes
            )
            return [
                exp.Filter(this=exp.Count(this=m_col), expression=exp.Where(this=c1)).as_(
                    f"{prefix}_rows"
                ),
                exp.Filter(
                    this=exp.Sum(this=_decimal_cast(metric.column)),
                    expression=exp.Where(this=c2),
                ).as_(f"{prefix}_num"),
                exp.Filter(this=exp.Count(this=m_col.copy()), expression=exp.Where(this=c3)).as_(
                    f"{prefix}_den"
                ),
            ]

        if isinstance(metric, CountMetric):
            cnt_c1: exp.Expr = _build_date_condition(
                plan.date_column, period, params, utc_offset_minutes=utc_offset_minutes
            )
            cnt_c2: exp.Expr = _build_date_condition(
                plan.date_column, period, params, utc_offset_minutes=utc_offset_minutes
            )
            if opts.count_unique_ids and plan.id_column is not None:
                id_col = exp.column(plan.id_column, quoted=True)
                cnt_expr: exp.Expr = exp.Count(this=exp.Distinct(expressions=[id_col]))
                if metric.column is not None:
                    non_null_m = exp.Not(
                        this=exp.Is(
                            this=exp.column(metric.column, quoted=True),
                            expression=exp.Null(),
                        )
                    )
                    cnt_c1 = exp.and_(cnt_c1, non_null_m)
                    cnt_c2 = exp.and_(cnt_c2, non_null_m.copy())
            elif metric.column is not None:
                cnt_expr = exp.Count(this=exp.column(metric.column, quoted=True))
            else:
                cnt_expr = exp.Count(this=exp.Star())
            return [
                exp.Filter(this=cnt_expr, expression=exp.Where(this=cnt_c1)).as_(
                    f"{prefix}_rows"
                ),
                exp.Filter(this=cnt_expr.copy(), expression=exp.Where(this=cnt_c2)).as_(
                    f"{prefix}_num"
                ),
                exp.Literal.number(1).as_(f"{prefix}_den"),
            ]

        if isinstance(metric, RatioMetric):
            num_col = exp.column(metric.numerator, quoted=True)
            den_col = exp.column(metric.denominator, quoted=True)
            non_null_both = exp.and_(
                exp.Not(this=exp.Is(this=num_col, expression=exp.Null())),
                exp.Not(this=exp.Is(this=den_col, expression=exp.Null())),
            )
            if opts.ratio_row_average:
                valid_row = exp.and_(
                    non_null_both,
                    exp.NEQ(
                        this=_decimal_cast(metric.denominator),
                        expression=exp.Literal.number(0),
                    ),
                )
                rc1 = exp.and_(
                    _build_date_condition(
                        plan.date_column, period, params, utc_offset_minutes=utc_offset_minutes
                    ),
                    valid_row,
                )
                rc2 = exp.and_(
                    _build_date_condition(
                        plan.date_column, period, params, utc_offset_minutes=utc_offset_minutes
                    ),
                    valid_row.copy(),
                )
                row_ratio = exp.Div(
                    this=_decimal_cast(metric.numerator),
                    expression=_decimal_cast(metric.denominator),
                )
                return [
                    exp.Filter(this=exp.Count(this=exp.Star()), expression=exp.Where(this=rc1)).as_(
                        f"{prefix}_rows"
                    ),
                    exp.Filter(this=exp.Avg(this=row_ratio), expression=exp.Where(this=rc2)).as_(
                        f"{prefix}_num"
                    ),
                    exp.Literal.number(1).as_(f"{prefix}_den"),
                ]

            rc1 = exp.and_(
                _build_date_condition(
                    plan.date_column, period, params, utc_offset_minutes=utc_offset_minutes
                ),
                non_null_both,
            )
            rc2 = exp.and_(
                _build_date_condition(
                    plan.date_column, period, params, utc_offset_minutes=utc_offset_minutes
                ),
                non_null_both.copy(),
            )
            rc3 = exp.and_(
                _build_date_condition(
                    plan.date_column, period, params, utc_offset_minutes=utc_offset_minutes
                ),
                non_null_both.copy(),
            )
            return [
                exp.Filter(this=exp.Count(this=exp.Star()), expression=exp.Where(this=rc1)).as_(
                    f"{prefix}_rows"
                ),
                exp.Filter(
                    this=exp.Sum(this=_decimal_cast(metric.numerator)),
                    expression=exp.Where(this=rc2),
                ).as_(f"{prefix}_num"),
                exp.Filter(
                    this=exp.Sum(this=_decimal_cast(metric.denominator)),
                    expression=exp.Where(this=rc3),
                ).as_(f"{prefix}_den"),
            ]

        raise ValueError(f"Unsupported metric op: {metric}")

    selects.extend(_period_exprs(plan.before, "before"))
    selects.extend(_period_exprs(plan.after, "after"))

    query = exp.select(*selects).from_(_base_source(opts.deduplicate))
    query = _apply_filters(query, plan, opts, params)

    if grouped and plan.group_by is not None:
        # Restrict grouped queries to the before/after window so out-of-window groups
        # never leak into Receipt.groups with 0 rows.
        in_before = _build_date_condition(
            plan.date_column, plan.before, params, utc_offset_minutes=utc_offset_minutes
        )
        in_after = _build_date_condition(
            plan.date_column, plan.after, params, utc_offset_minutes=utc_offset_minutes
        )
        query = query.where(exp.Paren(this=exp.or_(in_before, in_after)))
        grp_expr = _group_label_expr(plan.group_by)
        query = query.group_by(grp_expr).order_by(exp.Ordered(this=grp_expr.copy(), desc=False))

    return CompiledQuery(sql=query.sql(dialect="duckdb"), params=tuple(params))


def compile_blank_groups_probe(
    plan: AnalysisPlan,
    *,
    utc_offset_minutes: Optional[int] = None,
) -> CompiledQuery:
    """Count valid-metric rows in the filtered before/after slice with NULL/blank group_by."""
    if plan.group_by is None:
        raise ValueError("compile_blank_groups_probe requires plan.group_by.")
    params: list[SqlParam] = []
    in_before = _build_date_condition(
        plan.date_column, plan.before, params, utc_offset_minutes=utc_offset_minutes
    )
    in_after = _build_date_condition(
        plan.date_column, plan.after, params, utc_offset_minutes=utc_offset_minutes
    )
    query = (
        exp.select(exp.Count(this=exp.Star()).as_("blank_rows"))
        .from_(_base_source(False))
        .where(exp.Paren(this=exp.or_(in_before, in_after)))
        .where(exp.Is(this=_trimmed_varchar(plan.group_by), expression=exp.Null()))
    )
    valid_metric = _valid_metric_condition(plan)
    if valid_metric is not None:
        query = query.where(valid_metric)
    query = _apply_filters(query, plan, QueryOptions(), params)
    return CompiledQuery(sql=query.sql(dialect="duckdb"), params=tuple(params))


def compile_repeating_ids_probe(
    plan: AnalysisPlan,
    *,
    utc_offset_minutes: Optional[int] = None,
) -> CompiledQuery:
    """Check whether id_column repeats among valid-metric rows in either period."""
    if plan.id_column is None:
        raise ValueError("compile_repeating_ids_probe requires plan.id_column.")
    params: list[SqlParam] = []
    id_col = exp.column(plan.id_column, quoted=True)

    c1 = _build_date_condition(
        plan.date_column, plan.before, params, utc_offset_minutes=utc_offset_minutes
    )
    c2 = _build_date_condition(
        plan.date_column, plan.before, params, utc_offset_minutes=utc_offset_minutes
    )
    c3 = _build_date_condition(
        plan.date_column, plan.after, params, utc_offset_minutes=utc_offset_minutes
    )
    c4 = _build_date_condition(
        plan.date_column, plan.after, params, utc_offset_minutes=utc_offset_minutes
    )

    query = exp.select(
        exp.Filter(this=exp.Count(this=id_col), expression=exp.Where(this=c1)).as_("b_cnt"),
        exp.Filter(
            this=exp.Count(this=exp.Distinct(expressions=[id_col.copy()])),
            expression=exp.Where(this=c2),
        ).as_("b_dist"),
        exp.Filter(
            this=exp.Count(this=id_col.copy()), expression=exp.Where(this=c3)
        ).as_("a_cnt"),
        exp.Filter(
            this=exp.Count(this=exp.Distinct(expressions=[id_col.copy()])),
            expression=exp.Where(this=c4),
        ).as_("a_dist"),
    ).from_(_base_source(False))
    valid_metric = _valid_metric_condition(plan)
    if valid_metric is not None:
        query = query.where(valid_metric)
    query = _apply_filters(query, plan, QueryOptions(), params)
    return CompiledQuery(sql=query.sql(dialect="duckdb"), params=tuple(params))
