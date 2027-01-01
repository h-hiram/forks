from __future__ import annotations

import decimal
import math
from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Optional

import duckdb

from forks.engine.compile import (
    CompiledQuery,
    QueryOptions,
    SqlParam,
    compile_blank_groups_probe,
    compile_metric_comparison,
    compile_repeating_ids_probe,
)
from forks.engine.definitions import DefinitionsFile, apply_definitions_to_plan
from forks.engine.loader import LoadedDataset, load_csv
from forks.engine.plan import (
    AnalysisPlan,
    AvgMetric,
    CountMetric,
    RatioMetric,
    validate_plan_against_schema,
)
from forks.engine.receipt import (
    AnalyticalChoices,
    ForkRecord,
    GroupBreakdownRecord,
    QueryExecutionRecord,
    Receipt,
    current_versions,
)
from forks.engine.root_cause import analyze_root_cause
from forks.engine.verdict import (
    DECIMAL_PREC,
    DECIMAL_ROUNDING,
    ForkEvaluation,
    PeriodSummary,
    VerdictConfig,
    compute_pct_change,
    decide_verdict,
    evaluate_fork,
)


def _to_optional_decimal(val: object) -> Optional[Decimal]:
    if val is None:
        return None
    if isinstance(val, Decimal):
        return val if val.is_finite() else None
    if isinstance(val, int):
        return Decimal(val)
    if isinstance(val, float):
        # Only reached for DuckDB AVG(num/den) in ratio_row_average mode.
        if not math.isfinite(val):
            return None
        return Decimal(str(val))
    raise TypeError(f"Expected numeric or None from DuckDB, got {type(val).__name__}")


def _compute_period_value(num_raw: object, den_raw: object) -> Optional[Decimal]:
    num = _to_optional_decimal(num_raw)
    den = _to_optional_decimal(den_raw)
    if num is None or den is None or den == Decimal("0"):
        return None
    if den == Decimal("1"):
        return num
    with decimal.localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        ctx.rounding = DECIMAL_ROUNDING
        return num / den


def _serialize_params(params: tuple[SqlParam, ...]) -> tuple[str, ...]:
    out: list[str] = []
    for p in params:
        if isinstance(p, date):
            out.append(p.isoformat())
        else:
            out.append(p)
    return tuple(out)


def _execute_query(
    conn: duckdb.DuckDBPyConnection,
    plan: AnalysisPlan,
    options: QueryOptions,
    *,
    utc_offset_minutes: Optional[int],
) -> tuple[PeriodSummary, QueryExecutionRecord]:
    compiled: CompiledQuery = compile_metric_comparison(
        plan,
        options,
        utc_offset_minutes=utc_offset_minutes,
        grouped=False,
    )
    row = conn.execute(compiled.sql, list(compiled.params)).fetchone()
    if row is None:
        raise RuntimeError("Aggregate query returned no rows.")

    before_rows = int(row[0])
    before_value = _compute_period_value(row[1], row[2])
    after_rows = int(row[3])
    after_value = _compute_period_value(row[4], row[5])
    pct_change = compute_pct_change(before_value, after_value)

    group_sql: Optional[str] = None
    group_params: tuple[str, ...] = ()
    groups: list[GroupBreakdownRecord] = []
    if plan.group_by is not None:
        grp_compiled = compile_metric_comparison(
            plan,
            options,
            utc_offset_minutes=utc_offset_minutes,
            grouped=True,
        )
        group_sql = grp_compiled.sql
        group_params = _serialize_params(grp_compiled.params)
        grp_rows = conn.execute(grp_compiled.sql, list(grp_compiled.params)).fetchall()
        for g_row in grp_rows:
            g_label = str(g_row[0])
            g_b_rows = int(g_row[1])
            g_b_val = _compute_period_value(g_row[2], g_row[3])
            g_a_rows = int(g_row[4])
            g_a_val = _compute_period_value(g_row[5], g_row[6])
            g_pct = compute_pct_change(g_b_val, g_a_val)
            groups.append(
                GroupBreakdownRecord(
                    group=g_label,
                    before_rows=g_b_rows,
                    after_rows=g_a_rows,
                    before_value=g_b_val,
                    after_value=g_a_val,
                    pct_change=g_pct,
                )
            )

    summary = PeriodSummary(
        before_rows=before_rows,
        after_rows=after_rows,
        before_value=before_value,
        after_value=after_value,
        pct_change=pct_change,
    )
    record = QueryExecutionRecord(
        sql=compiled.sql,
        params=_serialize_params(compiled.params),
        before_rows=before_rows,
        after_rows=after_rows,
        before_value=before_value,
        after_value=after_value,
        pct_change=pct_change,
        group_sql=group_sql,
        group_params=group_params,
        groups=tuple(groups),
    )
    return summary, record


def _has_blank_groups_in_slice(
    conn: duckdb.DuckDBPyConnection,
    plan: AnalysisPlan,
    *,
    utc_offset_minutes: Optional[int],
) -> bool:
    if plan.group_by is None:
        return False
    probe = compile_blank_groups_probe(plan, utc_offset_minutes=utc_offset_minutes)
    row = conn.execute(probe.sql, list(probe.params)).fetchone()
    return row is not None and int(row[0]) > 0


def _has_repeating_ids_in_slice(
    conn: duckdb.DuckDBPyConnection,
    plan: AnalysisPlan,
    *,
    utc_offset_minutes: Optional[int],
) -> bool:
    if plan.id_column is None:
        return False
    probe = compile_repeating_ids_probe(plan, utc_offset_minutes=utc_offset_minutes)
    row = conn.execute(probe.sql, list(probe.params)).fetchone()
    if row is None:
        return False
    b_cnt, b_dist, a_cnt, a_dist = int(row[0]), int(row[1]), int(row[2]), int(row[3])
    return b_cnt > b_dist or a_cnt > a_dist


def _skipped_fork(rule: str, reason: str) -> ForkRecord:
    return ForkRecord(
        rule=rule,
        applied=False,
        execution=None,
        pp_diff=None,
        triggered_depends=False,
        reason=reason,
    )


def _filter_rule_name(plan: AnalysisPlan, idx: int) -> str:
    col = plan.filters[idx].column
    col_counts = Counter(f.column for f in plan.filters if f.testable)
    if col_counts[col] > 1:
        return f"filter:{col}[{idx}]"
    return f"filter:{col}"


def _run_fork_rules(
    *,
    loaded: LoadedDataset,
    plan: AnalysisPlan,
    baseline_summary: PeriodSummary,
    verdict_config: VerdictConfig,
    utc_offset_minutes: Optional[int],
) -> tuple[list[ForkEvaluation], list[ForkRecord]]:
    """Run all applicable deterministic fork rules one at a time from baseline."""
    conn = loaded.connection
    evaluations: list[ForkEvaluation] = []
    records: list[ForkRecord] = []

    def _apply_rule(
        rule_name: str,
        options: QueryOptions,
        *,
        require_row_change: bool = False,
        skip_reason: str = "No effect on the analyzed slice.",
    ) -> None:
        summary, record = _execute_query(
            conn, plan, options, utc_offset_minutes=utc_offset_minutes
        )
        if require_row_change and (
            summary.before_rows == baseline_summary.before_rows
            and summary.after_rows == baseline_summary.after_rows
        ):
            records.append(_skipped_fork(rule_name, skip_reason))
            return

        evaluation = evaluate_fork(
            rule=rule_name,
            baseline=baseline_summary,
            fork_summary=summary,
            config=verdict_config,
        )
        evaluations.append(evaluation)
        records.append(
            ForkRecord(
                rule=rule_name,
                applied=True,
                execution=record,
                pp_diff=evaluation.pp_diff,
                triggered_depends=evaluation.triggered_depends,
                reason=evaluation.reason,
            )
        )

    # Rule 1: duplicates (keep vs remove identical rows)
    if loaded.schema.has_exact_duplicates:
        _apply_rule(
            "duplicates",
            QueryOptions(deduplicate=True),
            require_row_change=True,
            skip_reason="No exact duplicate rows in the analyzed slice.",
        )
    else:
        records.append(_skipped_fork("duplicates", "No exact duplicate rows found in dataset."))

    # Rule 2: testable_filters (toggle each filter with testable=True individually)
    for idx, flt in enumerate(plan.filters):
        if not flt.testable:
            continue
        _apply_rule(
            _filter_rule_name(plan, idx),
            QueryOptions(skip_filter_indices=frozenset({idx})),
            require_row_change=True,
        )

    # Rule 3: blank_groups (keep blanks as 'Unknown' vs drop them)
    if plan.group_by is not None:
        if _has_blank_groups_in_slice(conn, plan, utc_offset_minutes=utc_offset_minutes):
            _apply_rule("blank_groups", QueryOptions(drop_blank_groups=True))
        else:
            records.append(
                _skipped_fork(
                    "blank_groups",
                    f"No blank values in group_by column '{plan.group_by}' within analyzed slice.",
                )
            )

    # Rule 4: count_unit (rows vs unique id_column for count or avg)
    if plan.id_column is not None and isinstance(plan.metric, (CountMetric, AvgMetric)):
        if _has_repeating_ids_in_slice(conn, plan, utc_offset_minutes=utc_offset_minutes):
            _apply_rule("count_unit", QueryOptions(count_unique_ids=True))
        else:
            records.append(
                _skipped_fork(
                    "count_unit",
                    f"No repeating IDs in '{plan.id_column}' within analyzed slice.",
                )
            )

    # Rule 5: ratio_method (ratio of totals vs average of row ratios)
    if isinstance(plan.metric, RatioMetric):
        _apply_rule("ratio_method", QueryOptions(ratio_row_average=True))

    return evaluations, records


def _run_analysis_loaded(
    *,
    loaded: LoadedDataset,
    plan: AnalysisPlan,
    config: Optional[VerdictConfig] = None,
    definitions: Optional[DefinitionsFile] = None,
) -> Receipt:
    """Execute full analysis on an already-loaded, locked DuckDB dataset snapshot."""
    verdict_config = config if config is not None else VerdictConfig()
    effective_plan = plan
    applied_defs: tuple[str, ...] = ()
    if definitions is not None:
        effective_plan, applied_defs = apply_definitions_to_plan(plan, definitions)

    validate_plan_against_schema(effective_plan, loaded.schema)

    date_col_info = loaded.schema.columns[effective_plan.date_column]
    utc_offset = date_col_info.utc_offset_minutes if date_col_info.is_timestamptz else None
    tz_label = date_col_info.timezone_label if date_col_info.is_timestamptz else "UTC"

    baseline_summary, baseline_record = _execute_query(
        loaded.connection,
        effective_plan,
        QueryOptions(),
        utc_offset_minutes=utc_offset,
    )

    baseline_sufficient = (
        baseline_summary.before_rows >= verdict_config.min_rows
        and baseline_summary.after_rows >= verdict_config.min_rows
        and baseline_summary.pct_change is not None
    )

    if not baseline_sufficient:
        fork_evaluations: list[ForkEvaluation] = []
        fork_records: list[ForkRecord] = [
            _skipped_fork(
                "duplicates",
                "Skipped because baseline did not meet minimum data requirements.",
            )
        ]
    else:
        fork_evaluations, fork_records = _run_fork_rules(
            loaded=loaded,
            plan=effective_plan,
            baseline_summary=baseline_summary,
            verdict_config=verdict_config,
            utc_offset_minutes=utc_offset,
        )

    decision = decide_verdict(baseline_summary, fork_evaluations, verdict_config)
    root_cause = analyze_root_cause(
        baseline=baseline_summary,
        groups=baseline_record.groups,
        metric_op=effective_plan.metric.op,
        config=verdict_config,
    )

    return Receipt(
        versions=current_versions(),
        dataset_filename=loaded.schema.filename,
        dataset_sha256=loaded.schema.sha256,
        thresholds=verdict_config,
        analytical_choices=AnalyticalChoices(
            exclusion_null_handling="keep_nulls",
            blank_group_handling="label_unknown",
            timezone=tz_label,
        ),
        applied_definitions=applied_defs,
        plan=effective_plan,
        baseline=baseline_record,
        root_cause=root_cause,
        forks=tuple(fork_records),
        verdict=decision.verdict,
        verdict_reason=decision.reason,
    )


def run_analysis(
    csv_path: Path,
    plan: AnalysisPlan,
    config: Optional[VerdictConfig] = None,
    definitions: Optional[DefinitionsFile] = None,
) -> Receipt:
    """End-to-end analysis:
    load & lock DuckDB -> apply definitions -> validate plan -> baseline -> forks -> receipt.
    """
    loaded = load_csv(csv_path)
    try:
        return _run_analysis_loaded(
            loaded=loaded,
            plan=plan,
            config=config,
            definitions=definitions,
        )
    finally:
        loaded.close()
