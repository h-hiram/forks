from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Optional

import duckdb

from forks.engine.compile import CompiledQuery, SqlParam, compile_sum_comparison
from forks.engine.loader import load_csv
from forks.engine.plan import AnalysisPlan, validate_plan_against_schema
from forks.engine.receipt import (
    AnalyticalChoices,
    ForkRecord,
    QueryExecutionRecord,
    Receipt,
    current_versions,
)
from forks.engine.verdict import (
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
        return val
    if isinstance(val, int):
        return Decimal(val)
    raise TypeError(f"Expected Decimal, int, or None from DuckDB sum, got {type(val).__name__}")


def _serialize_params(params: tuple[SqlParam, ...]) -> tuple[str, ...]:
    out: list[str] = []
    for p in params:
        if isinstance(p, date):
            out.append(p.isoformat())
        else:
            out.append(p)
    return tuple(out)


def _execute_compiled(
    conn: duckdb.DuckDBPyConnection,
    compiled: CompiledQuery,
) -> tuple[PeriodSummary, QueryExecutionRecord]:
    row = conn.execute(compiled.sql, list(compiled.params)).fetchone()
    if row is None:
        raise RuntimeError("Aggregate query returned no rows.")

    before_rows = int(row[0])
    before_value = _to_optional_decimal(row[1])
    after_rows = int(row[2])
    after_value = _to_optional_decimal(row[3])
    pct_change = compute_pct_change(before_value, after_value)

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
    )
    return summary, record


def run_analysis(
    csv_path: Path,
    plan: AnalysisPlan,
    config: Optional[VerdictConfig] = None,
) -> Receipt:
    """End-to-end Milestone 1 analysis:
    load & lock DuckDB -> validate plan -> baseline sum -> duplicates fork -> verdict -> receipt.
    """
    verdict_config = config if config is not None else VerdictConfig()
    loaded = load_csv(csv_path)
    try:
        validate_plan_against_schema(plan, loaded.schema)

        date_col_info = loaded.schema.columns[plan.date_column]
        utc_offset = date_col_info.utc_offset_minutes if date_col_info.is_timestamptz else None
        tz_label = date_col_info.timezone_label if date_col_info.is_timestamptz else "UTC"

        # 1. Baseline query
        baseline_compiled = compile_sum_comparison(
            plan, deduplicate=False, utc_offset_minutes=utc_offset
        )
        baseline_summary, baseline_record = _execute_compiled(loaded.connection, baseline_compiled)

        # 2. Duplicates fork rule: skip if baseline already fails data requirements,
        # and only mark applied when duplicates actually exist in the analyzed slice.
        fork_evaluations: list[ForkEvaluation] = []
        fork_records: list[ForkRecord] = []

        baseline_sufficient = (
            baseline_summary.before_rows >= verdict_config.min_rows
            and baseline_summary.after_rows >= verdict_config.min_rows
            and baseline_summary.pct_change is not None
        )

        if not baseline_sufficient:
            fork_records.append(
                ForkRecord(
                    rule="duplicates",
                    applied=False,
                    execution=None,
                    pp_diff=None,
                    triggered_depends=False,
                    reason="Skipped because baseline did not meet minimum data requirements.",
                )
            )
        elif loaded.schema.has_exact_duplicates:
            dup_compiled = compile_sum_comparison(
                plan, deduplicate=True, utc_offset_minutes=utc_offset
            )
            dup_summary, dup_record = _execute_compiled(loaded.connection, dup_compiled)
            slice_had_duplicates = (
                dup_summary.before_rows != baseline_summary.before_rows
                or dup_summary.after_rows != baseline_summary.after_rows
            )
            if slice_had_duplicates:
                dup_eval = evaluate_fork(
                    rule="duplicates",
                    baseline=baseline_summary,
                    fork_summary=dup_summary,
                    config=verdict_config,
                )
                fork_evaluations.append(dup_eval)
                fork_records.append(
                    ForkRecord(
                        rule="duplicates",
                        applied=True,
                        execution=dup_record,
                        pp_diff=dup_eval.pp_diff,
                        triggered_depends=dup_eval.triggered_depends,
                        reason=dup_eval.reason,
                    )
                )
            else:
                fork_records.append(
                    ForkRecord(
                        rule="duplicates",
                        applied=False,
                        execution=None,
                        pp_diff=None,
                        triggered_depends=False,
                        reason="No exact duplicate rows in the analyzed slice.",
                    )
                )
        else:
            fork_records.append(
                ForkRecord(
                    rule="duplicates",
                    applied=False,
                    execution=None,
                    pp_diff=None,
                    triggered_depends=False,
                    reason="No exact duplicate rows found in dataset.",
                )
            )

        # 3. Verdict
        decision = decide_verdict(baseline_summary, fork_evaluations, verdict_config)

        # 4. Receipt
        return Receipt(
            versions=current_versions(),
            dataset_filename=loaded.schema.filename,
            dataset_sha256=loaded.schema.sha256,
            thresholds=verdict_config,
            analytical_choices=AnalyticalChoices(
                exclusion_null_handling="keep_nulls",
                timezone=tz_label,
            ),
            plan=plan,
            baseline=baseline_record,
            forks=tuple(fork_records),
            verdict=decision.verdict,
            verdict_reason=decision.reason,
        )
    finally:
        loaded.close()
