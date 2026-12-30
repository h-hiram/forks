from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from forks.engine.forks import run_analysis
from forks.engine.plan import AnalysisPlan, DateRange, PlanValidationError, SumMetric
from forks.engine.verdict import Verdict, VerdictConfig

FIXTURES_DIR = Path(__file__).parent / "fixtures"

OCT_NOV_PLAN = AnalysisPlan(
    metric=SumMetric(op="sum", column="amount"),
    date_column="order_date",
    before=DateRange(start=date(2026, 10, 1), end=date(2026, 10, 31)),
    after=DateRange(start=date(2026, 11, 1), end=date(2026, 11, 30)),
)


def _write_raw_csv(path: Path, content: str) -> Path:
    path.write_text(content.strip() + "\n", encoding="utf-8")
    return path


def test_user_sample_csv_with_min_rows_2() -> None:
    """User's CSV: Oct=200 (2 rows), Nov baseline=250 (3 rows, +25%),
    Nov deduped=150 (2 rows, -25%), pp_diff=50 pp, direction flip -> Depends.
    """
    receipt = run_analysis(
        FIXTURES_DIR / "user_sample.csv",
        OCT_NOV_PLAN,
        VerdictConfig(min_rows=2),
    )

    assert receipt.baseline.before_rows == 2
    assert receipt.baseline.before_value == Decimal("200")
    assert receipt.baseline.after_rows == 3
    assert receipt.baseline.after_value == Decimal("250")
    assert receipt.baseline.pct_change == Decimal("25")

    dup_fork = receipt.forks[0]
    assert dup_fork.rule == "duplicates"
    assert dup_fork.applied is True
    assert dup_fork.execution is not None
    assert dup_fork.execution.before_rows == 2
    assert dup_fork.execution.before_value == Decimal("200")
    assert dup_fork.execution.after_rows == 2
    assert dup_fork.execution.after_value == Decimal("150")
    assert dup_fork.execution.pct_change == Decimal("-25")
    assert dup_fork.pp_diff == Decimal("50")
    assert dup_fork.triggered_depends is True
    assert receipt.verdict == Verdict.DEPENDS


def test_user_sample_csv_default_min_rows_30() -> None:
    """With default min_rows=30, user's 5-row CSV returns Not enough data."""
    receipt = run_analysis(FIXTURES_DIR / "user_sample.csv", OCT_NOV_PLAN)
    assert receipt.verdict == Verdict.NOT_ENOUGH_DATA
    assert receipt.forks[0].applied is False


def test_plus_0300_offset_at_month_boundary(tmp_path: Path) -> None:
    """2026-11-01 01:30:00+03:00 is Nov 1 in +03:00, but Oct 31 22:30 UTC.
    Preserving the dataset's uniform +03:00 offset keeps row 3 in November:
    Oct=2 rows (200), Nov=2 rows (200), 0%, recorded in receipt.analytical_choices.
    """
    csv_path = _write_raw_csv(
        tmp_path / "tz_plus03.csv",
        """
order_id,order_date,amount
1,2026-10-05 10:00:00+03:00,100
2,2026-10-31 23:30:00+03:00,100
3,2026-11-01 01:30:00+03:00,100
4,2026-11-15 12:00:00+03:00,100
        """,
    )
    receipt = run_analysis(csv_path, OCT_NOV_PLAN, VerdictConfig(min_rows=2))
    assert receipt.baseline.before_rows == 2
    assert receipt.baseline.after_rows == 2
    assert receipt.baseline.pct_change == Decimal("0")
    assert receipt.analytical_choices.timezone == "+03:00"
    assert receipt.analytical_choices.exclusion_null_handling == "keep_nulls"
    assert receipt.verdict == Verdict.HOLDS


def test_baseline_total_of_zero(tmp_path: Path) -> None:
    """Oct sums to 0 (+100 and -100) -> pct_change is None -> Not enough data."""
    csv_path = _write_raw_csv(
        tmp_path / "zero_baseline.csv",
        """
order_id,order_date,amount
1,2026-10-05,100
2,2026-10-15,-100
3,2026-11-05,50
4,2026-11-15,50
        """,
    )
    receipt = run_analysis(csv_path, OCT_NOV_PLAN, VerdictConfig(min_rows=2))
    assert receipt.baseline.before_value == Decimal("0")
    assert receipt.baseline.pct_change is None
    assert receipt.verdict == Verdict.NOT_ENOUGH_DATA


def test_negative_baseline_total(tmp_path: Path) -> None:
    """Oct sums to -100, Nov sums to -50 -> +50% improvement via / abs(before)."""
    csv_path = _write_raw_csv(
        tmp_path / "negative_baseline.csv",
        """
order_id,order_date,amount
1,2026-10-05,-50
2,2026-10-15,-50
3,2026-11-05,-25
4,2026-11-15,-25
        """,
    )
    receipt = run_analysis(csv_path, OCT_NOV_PLAN, VerdictConfig(min_rows=2))
    assert receipt.baseline.before_value == Decimal("-100")
    assert receipt.baseline.after_value == Decimal("-50")
    assert receipt.baseline.pct_change == Decimal("50")
    assert receipt.verdict == Verdict.HOLDS


def test_tiny_flip_plus_0_1_vs_minus_0_1_should_be_no_meaningful_change(tmp_path: Path) -> None:
    """Before=1000, Baseline After=1001 (+0.1%), Deduped After=999 (-0.1%).
    Both values are inside the +/-0.5 pp deadband -> Holds ('no meaningful change').
    """
    csv_path = _write_raw_csv(
        tmp_path / "tiny_flip.csv",
        """
order_id,order_date,amount
1,2026-10-05,500.00
2,2026-10-15,500.00
3,2026-11-05,997.00
4,2026-11-15,2.00
4,2026-11-15,2.00
        """,
    )
    receipt = run_analysis(
        csv_path,
        OCT_NOV_PLAN,
        VerdictConfig(pp_tolerance=Decimal("2.0"), min_rows=2),
    )
    assert receipt.baseline.pct_change == Decimal("0.1")
    assert receipt.forks[0].execution is not None
    assert receipt.forks[0].execution.pct_change == Decimal("-0.1")
    assert receipt.verdict == Verdict.HOLDS
    assert "no meaningful change" in receipt.verdict_reason.lower()


def test_removing_duplicates_pushes_period_below_min_rows(tmp_path: Path) -> None:
    """Oct has 3 rows (2 unique + 1 duplicate), Nov has 3 unique rows, min_rows=3.
    Baseline passes min_rows=3, deduped Oct drops to 2 < 3 -> Depends.
    """
    csv_path = _write_raw_csv(
        tmp_path / "drop_below_min_rows.csv",
        """
order_id,order_date,amount
1,2026-10-05,100
2,2026-10-15,100
2,2026-10-15,100
3,2026-11-05,100
4,2026-11-10,100
5,2026-11-15,100
        """,
    )
    receipt = run_analysis(csv_path, OCT_NOV_PLAN, VerdictConfig(min_rows=3))
    assert receipt.baseline.before_rows == 3
    assert receipt.forks[0].applied is True
    assert receipt.forks[0].execution is not None
    assert receipt.forks[0].execution.before_rows == 2
    assert receipt.forks[0].triggered_depends is True
    assert receipt.verdict == Verdict.DEPENDS


def test_ambiguous_slash_dates_should_be_rejected(tmp_path: Path) -> None:
    """Dates like 03/04/2026 are ambiguous between MM/DD/YYYY and DD/MM/YYYY.
    Must reject with PlanValidationError instead of silently guessing DD/MM/YYYY.
    """
    csv_path = _write_raw_csv(
        tmp_path / "ambiguous_dates.csv",
        """
order_id,order_date,amount
1,03/04/2026,100
2,03/05/2026,100
3,04/05/2026,120
4,04/06/2026,120
        """,
    )
    mar_apr_plan = AnalysisPlan(
        metric=SumMetric(op="sum", column="amount"),
        date_column="order_date",
        before=DateRange(start=date(2026, 3, 1), end=date(2026, 3, 31)),
        after=DateRange(start=date(2026, 4, 1), end=date(2026, 4, 30)),
    )
    with pytest.raises(PlanValidationError, match="ambiguous"):
        run_analysis(csv_path, mar_apr_plan, VerdictConfig(min_rows=2))


def test_negative_offset_and_semicolon_ambiguous_dates(tmp_path: Path) -> None:
    """Verify negative UTC offset (-05:00) at month boundary and semicolon-delimited
    ambiguous dates are handled identically to comma-delimited CSVs.
    """
    neg_tz_csv = _write_raw_csv(
        tmp_path / "tz_minus05.csv",
        """
order_id,order_date,amount
1,2026-10-05 10:00:00-05:00,100
2,2026-10-31 21:30:00-05:00,100
3,2026-11-01 10:00:00-05:00,100
4,2026-11-15 12:00:00-05:00,100
        """,
    )
    receipt = run_analysis(neg_tz_csv, OCT_NOV_PLAN, VerdictConfig(min_rows=2))
    assert receipt.baseline.before_rows == 2
    assert receipt.baseline.after_rows == 2
    assert receipt.analytical_choices.timezone == "-05:00"

    semi_csv = _write_raw_csv(
        tmp_path / "semi_ambig.csv",
        """
order_id;order_date;amount
1;03/04/2026;100
2;03/05/2026;100
3;04/05/2026;120
4;04/06/2026;120
        """,
    )
    mar_apr_plan = AnalysisPlan(
        metric=SumMetric(op="sum", column="amount"),
        date_column="order_date",
        before=DateRange(start=date(2026, 3, 1), end=date(2026, 3, 31)),
        after=DateRange(start=date(2026, 4, 1), end=date(2026, 4, 30)),
    )
    with pytest.raises(PlanValidationError, match="ambiguous"):
        run_analysis(semi_csv, mar_apr_plan, VerdictConfig(min_rows=2))
