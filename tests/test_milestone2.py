from __future__ import annotations

import csv
import decimal
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from forks.cli import main as cli_main
from forks.engine.forks import run_analysis
from forks.engine.plan import (
    AnalysisPlan,
    AvgMetric,
    CountMetric,
    DateRange,
    FilterSpec,
    MetricSpec,
    RatioMetric,
    SumMetric,
)
from forks.engine.receipt import Receipt, replay_receipt
from forks.engine.verdict import Verdict, VerdictConfig

OCT_RANGE = DateRange(start=date(2026, 10, 1), end=date(2026, 10, 31))
NOV_RANGE = DateRange(start=date(2026, 11, 1), end=date(2026, 11, 30))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _oct(day_index: int) -> str:
    return (date(2026, 10, 1) + timedelta(days=day_index % 31)).isoformat()


def _nov(day_index: int) -> str:
    return (date(2026, 11, 1) + timedelta(days=day_index % 30)).isoformat()


def _plan(
    metric: MetricSpec,
    *,
    group_by: str | None = None,
    id_column: str | None = None,
    filters: tuple[FilterSpec, ...] = (),
) -> AnalysisPlan:
    return AnalysisPlan(
        metric=metric,
        date_column="order_date",
        before=OCT_RANGE,
        after=NOV_RANGE,
        group_by=group_by,
        id_column=id_column,
        filters=filters,
    )


class TestAllFourMetricsHandCalculated:
    def test_sum_metric_exact_decimal(self, tmp_path: Path) -> None:
        """Oct: 10.25 + 19.75 = 30.00 (2 rows).
        Nov: 18.50 + 26.50 = 45.00 (2 rows).
        pct_change = (45.00 - 30.00) / 30.00 * 100 = +50%.
        """
        csv_path = _write_csv(
            tmp_path / "sum.csv",
            ["order_id", "order_date", "amount"],
            [
                {"order_id": "o1", "order_date": _oct(0), "amount": "10.25"},
                {"order_id": "o2", "order_date": _oct(1), "amount": "19.75"},
                {"order_id": "n1", "order_date": _nov(0), "amount": "18.50"},
                {"order_id": "n2", "order_date": _nov(1), "amount": "26.50"},
            ],
        )
        receipt = run_analysis(
            csv_path,
            _plan(SumMetric(op="sum", column="amount")),
            VerdictConfig(min_rows=2),
        )
        assert receipt.baseline.before_rows == 2
        assert receipt.baseline.after_rows == 2
        assert receipt.baseline.before_value == Decimal("30.00")
        assert receipt.baseline.after_value == Decimal("45.00")
        assert receipt.baseline.pct_change == Decimal("50")
        assert receipt.verdict == Verdict.HOLDS

    def test_avg_metric_exact_decimal_and_null_exclusion(self, tmp_path: Path) -> None:
        """Oct: [10.00, 15.00, NULL] -> 2 rows, avg = 25.00 / 2 = 12.50.
        Nov: [12.00, 18.00, NULL] -> 2 rows, avg = 30.00 / 2 = 15.00.
        pct_change = (15.00 - 12.50) / 12.50 * 100 = +20%.
        """
        csv_path = _write_csv(
            tmp_path / "avg.csv",
            ["order_id", "order_date", "amount"],
            [
                {"order_id": "o1", "order_date": _oct(0), "amount": "10.00"},
                {"order_id": "o2", "order_date": _oct(1), "amount": "15.00"},
                {"order_id": "o3", "order_date": _oct(2), "amount": ""},
                {"order_id": "n1", "order_date": _nov(0), "amount": "12.00"},
                {"order_id": "n2", "order_date": _nov(1), "amount": "18.00"},
                {"order_id": "n3", "order_date": _nov(2), "amount": ""},
            ],
        )
        receipt = run_analysis(
            csv_path,
            _plan(AvgMetric(op="avg", column="amount")),
            VerdictConfig(min_rows=2),
        )
        assert receipt.baseline.before_rows == 2
        assert receipt.baseline.after_rows == 2
        assert receipt.baseline.before_value == Decimal("12.50")
        assert receipt.baseline.after_value == Decimal("15.00")
        assert receipt.baseline.pct_change == Decimal("20")
        assert receipt.verdict == Verdict.HOLDS

    def test_avg_metric_pinned_28_digit_decimal_precision(self, tmp_path: Path) -> None:
        """Oct: [10, 10, 10] -> avg = 10.
        Nov: [10, 10, 11] -> avg = 31 / 3 under 28-digit ROUND_HALF_EVEN.
        pct_change = ((31/3) - 10) / 10 * 100.
        """
        csv_path = _write_csv(
            tmp_path / "avg_prec.csv",
            ["order_id", "order_date", "amount"],
            [
                {"order_id": "o1", "order_date": _oct(0), "amount": "10.00"},
                {"order_id": "o2", "order_date": _oct(1), "amount": "10.00"},
                {"order_id": "o3", "order_date": _oct(2), "amount": "10.00"},
                {"order_id": "n1", "order_date": _nov(0), "amount": "10.00"},
                {"order_id": "n2", "order_date": _nov(1), "amount": "10.00"},
                {"order_id": "n3", "order_date": _nov(2), "amount": "11.00"},
            ],
        )
        with decimal.localcontext() as ctx:
            ctx.prec = 28
            ctx.rounding = decimal.ROUND_HALF_EVEN
            expected_after = Decimal("31") / Decimal("3")
            expected_pct = ((expected_after - Decimal("10")) / Decimal("10")) * Decimal("100")

        receipt = run_analysis(
            csv_path,
            _plan(AvgMetric(op="avg", column="amount")),
            VerdictConfig(min_rows=2),
        )
        assert receipt.baseline.before_value == Decimal("10")
        assert receipt.baseline.after_value == expected_after
        assert receipt.baseline.pct_change == expected_pct

    def test_count_metric_without_column_and_with_column(self, tmp_path: Path) -> None:
        """Oct: 4 rows (2 with non-null notes, 2 with empty/NULL notes).
        Nov: 5 rows (3 with non-null notes, 2 with empty/NULL notes).
        - count (no column): 4 -> 5 (+25%)
        - count (column='notes'): 2 -> 3 (+50%)
        """
        csv_path = _write_csv(
            tmp_path / "count.csv",
            ["order_id", "order_date", "notes"],
            [
                {"order_id": "o1", "order_date": _oct(0), "notes": "vip"},
                {"order_id": "o2", "order_date": _oct(1), "notes": "gift"},
                {"order_id": "o3", "order_date": _oct(2), "notes": ""},
                {"order_id": "o4", "order_date": _oct(3), "notes": ""},
                {"order_id": "n1", "order_date": _nov(0), "notes": "vip"},
                {"order_id": "n2", "order_date": _nov(1), "notes": "gift"},
                {"order_id": "n3", "order_date": _nov(2), "notes": "rush"},
                {"order_id": "n4", "order_date": _nov(3), "notes": ""},
                {"order_id": "n5", "order_date": _nov(4), "notes": ""},
            ],
        )
        rec_star = run_analysis(
            csv_path,
            _plan(CountMetric(op="count")),
            VerdictConfig(min_rows=2),
        )
        assert rec_star.baseline.before_rows == 4
        assert rec_star.baseline.after_rows == 5
        assert rec_star.baseline.before_value == Decimal("4")
        assert rec_star.baseline.after_value == Decimal("5")
        assert rec_star.baseline.pct_change == Decimal("25")
        assert rec_star.verdict == Verdict.HOLDS

        rec_col = run_analysis(
            csv_path,
            _plan(CountMetric(op="count", column="notes")),
            VerdictConfig(min_rows=2),
        )
        assert rec_col.baseline.before_rows == 2
        assert rec_col.baseline.after_rows == 3
        assert rec_col.baseline.before_value == Decimal("2")
        assert rec_col.baseline.after_value == Decimal("3")
        assert rec_col.baseline.pct_change == Decimal("50")
        assert rec_col.verdict == Verdict.HOLDS

    def test_ratio_metric_excludes_partial_null_pairs(self, tmp_path: Path) -> None:
        """Oct: (100,10), (200,40), (NULL,50), (500,NULL) -> 2 valid rows; SUM=300/50 = 6.
        Nov: (150,20), (210,20) -> 2 valid rows; SUM=360/40 = 9.
        pct_change = (9 - 6) / 6 * 100 = +50%.
        """
        csv_path = _write_csv(
            tmp_path / "ratio_nulls.csv",
            ["order_id", "order_date", "revenue", "clicks"],
            [
                {"order_id": "o1", "order_date": _oct(0), "revenue": "100.00", "clicks": "10"},
                {"order_id": "o2", "order_date": _oct(1), "revenue": "200.00", "clicks": "40"},
                {"order_id": "o3", "order_date": _oct(2), "revenue": "", "clicks": "50"},
                {"order_id": "o4", "order_date": _oct(3), "revenue": "500.00", "clicks": ""},
                {"order_id": "n1", "order_date": _nov(0), "revenue": "150.00", "clicks": "20"},
                {"order_id": "n2", "order_date": _nov(1), "revenue": "210.00", "clicks": "20"},
            ],
        )
        receipt = run_analysis(
            csv_path,
            _plan(RatioMetric(op="ratio", numerator="revenue", denominator="clicks")),
            VerdictConfig(min_rows=2),
        )
        assert receipt.baseline.before_rows == 2
        assert receipt.baseline.after_rows == 2
        assert receipt.baseline.before_value == Decimal("6")
        assert receipt.baseline.after_value == Decimal("9")
        assert receipt.baseline.pct_change == Decimal("50")


class TestAllFiveForkRules:
    def test_rule1_duplicates_applied_and_skipped(self, tmp_path: Path) -> None:
        """Exact duplicates in Oct shift pct_change from +50% to +20% (pp_diff = 30 -> Depends)."""
        dup_row = {"order_id": "o1", "order_date": _oct(0), "amount": "25.00"}
        csv_dup = _write_csv(
            tmp_path / "r1_dup.csv",
            ["order_id", "order_date", "amount"],
            [
                dup_row,
                dict(dup_row),  # exact duplicate -> baseline Oct = 125, deduped Oct = 100
                {"order_id": "o2", "order_date": _oct(1), "amount": "75.00"},
                {"order_id": "n1", "order_date": _nov(0), "amount": "75.00"},
                {"order_id": "n2", "order_date": _nov(1), "amount": "75.00"},
            ],
        )
        rec = run_analysis(
            csv_dup,
            _plan(SumMetric(op="sum", column="amount")),
            VerdictConfig(min_rows=2, pp_tolerance=Decimal("2.0")),
        )
        # Baseline: 125 -> 150 = +20%
        # Deduped:  100 -> 150 = +50%
        assert rec.baseline.before_rows == 3
        assert rec.baseline.before_value == Decimal("125.00")
        assert rec.baseline.after_value == Decimal("150.00")
        assert rec.baseline.pct_change == Decimal("20")

        dup_fork = next(f for f in rec.forks if f.rule == "duplicates")
        assert dup_fork.applied is True
        assert dup_fork.execution is not None
        assert dup_fork.execution.before_rows == 2
        assert dup_fork.execution.before_value == Decimal("100.00")
        assert dup_fork.execution.pct_change == Decimal("50")
        assert dup_fork.pp_diff == Decimal("30")
        assert dup_fork.triggered_depends is True
        assert rec.verdict == Verdict.DEPENDS

    def test_rule2_multiple_testable_filters_different_and_same_columns_plus_locked(
        self, tmp_path: Path
    ) -> None:
        """Tests:
        1. Two testable=True filters on different columns ('status', 'channel')
           toggled one at a time.
        2. Two testable=True filters on the same column ('status') toggled one at a time.
        3. testable=False filter is never perturbed.
        4. testable=True filter with no matching rows in slice is skipped.
        """
        rows = [
            # Oct
            {
                "order_id": "o1",
                "order_date": _oct(0),
                "amount": "50.00",
                "status": "completed",
                "channel": "web",
            },
            {
                "order_id": "o2",
                "order_date": _oct(1),
                "amount": "50.00",
                "status": "completed",
                "channel": "web",
            },
            {
                "order_id": "o3",
                "order_date": _oct(2),
                "amount": "100.00",
                "status": "refunded",
                "channel": "web",
            },
            {
                "order_id": "o4",
                "order_date": _oct(3),
                "amount": "300.00",
                "status": "completed",
                "channel": "bot",
            },
            {
                "order_id": "o5",
                "order_date": _oct(4),
                "amount": "999.00",
                "status": "refunded",
                "channel": "bot",
            },
            {
                "order_id": "o6",
                "order_date": _oct(5),
                "amount": "300.00",
                "status": "cancelled",
                "channel": "web",
            },
            # Nov
            {
                "order_id": "n1",
                "order_date": _nov(0),
                "amount": "60.00",
                "status": "completed",
                "channel": "web",
            },
            {
                "order_id": "n2",
                "order_date": _nov(1),
                "amount": "60.00",
                "status": "completed",
                "channel": "web",
            },
            {
                "order_id": "n3",
                "order_date": _nov(2),
                "amount": "20.00",
                "status": "refunded",
                "channel": "web",
            },
            {
                "order_id": "n4",
                "order_date": _nov(3),
                "amount": "40.00",
                "status": "completed",
                "channel": "bot",
            },
            {
                "order_id": "n5",
                "order_date": _nov(4),
                "amount": "40.00",
                "status": "cancelled",
                "channel": "web",
            },
        ]
        csv_path = _write_csv(
            tmp_path / "filters.csv",
            ["order_id", "order_date", "amount", "status", "channel"],
            rows,
        )

        # Case A: Two testable filters on different columns + one locked (testable=False) filter
        plan_multi_col = _plan(
            SumMetric(op="sum", column="amount"),
            filters=(
                FilterSpec(column="status", op="neq", values=("cancelled",), testable=False),
                FilterSpec(column="status", op="neq", values=("refunded",), testable=True),
                FilterSpec(column="channel", op="neq", values=("bot",), testable=True),
            ),
        )
        rec_a = run_analysis(csv_path, plan_multi_col, VerdictConfig(min_rows=2))

        # Baseline: only completed/web -> Oct=100 (2), Nov=120 (2), +20%
        assert rec_a.baseline.before_rows == 2
        assert rec_a.baseline.before_value == Decimal("100.00")
        assert rec_a.baseline.after_rows == 2
        assert rec_a.baseline.after_value == Decimal("120.00")
        assert rec_a.baseline.pct_change == Decimal("20")

        # Exactly 2 filter forks (locked 'cancelled' filter must NOT produce a fork)
        filter_forks = [f for f in rec_a.forks if f.rule.startswith("filter:")]
        assert [f.rule for f in filter_forks] == ["filter:status", "filter:channel"]

        # filter:status skips 'refunded' but KEEPS channel!='bot' and status!='cancelled'
        # Oct = 100 + 100 = 200 (3 rows); Nov = 120 + 20 = 140 (3 rows) -> -30%, pp_diff=50
        f_status = filter_forks[0]
        assert f_status.applied is True
        assert f_status.execution is not None
        assert f_status.execution.before_rows == 3
        assert f_status.execution.before_value == Decimal("200.00")
        assert f_status.execution.after_rows == 3
        assert f_status.execution.after_value == Decimal("140.00")
        assert f_status.execution.pct_change == Decimal("-30")
        assert f_status.pp_diff == Decimal("50")
        assert f_status.triggered_depends is True

        # filter:channel skips 'bot' but KEEPS status!='refunded' and status!='cancelled'
        # Oct = 100 + 300 = 400 (3 rows); Nov = 120 + 40 = 160 (3 rows) -> -60%, pp_diff=80
        f_chan = filter_forks[1]
        assert f_chan.applied is True
        assert f_chan.execution is not None
        assert f_chan.execution.before_rows == 3
        assert f_chan.execution.before_value == Decimal("400.00")
        assert f_chan.execution.after_rows == 3
        assert f_chan.execution.after_value == Decimal("160.00")
        assert f_chan.execution.pct_change == Decimal("-60")
        assert f_chan.pp_diff == Decimal("80")
        assert f_chan.triggered_depends is True
        assert rec_a.verdict == Verdict.DEPENDS

        # Case B: Two testable filters on the SAME column ('status') + locked channel filter
        plan_same_col = _plan(
            SumMetric(op="sum", column="amount"),
            filters=(
                FilterSpec(column="channel", op="neq", values=("bot",), testable=False),
                FilterSpec(column="status", op="neq", values=("refunded",), testable=True),
                FilterSpec(column="status", op="neq", values=("cancelled",), testable=True),
            ),
        )
        rec_b = run_analysis(csv_path, plan_same_col, VerdictConfig(min_rows=2))
        same_col_forks = [f for f in rec_b.forks if f.rule.startswith("filter:status[")]
        assert [f.rule for f in same_col_forks] == ["filter:status[1]", "filter:status[2]"]
        # First relaxes 'refunded' -> Oct=200, Nov=140, -30%
        assert same_col_forks[0].execution is not None
        assert same_col_forks[0].execution.before_value == Decimal("200.00")
        assert same_col_forks[0].execution.pct_change == Decimal("-30")
        # Second relaxes 'cancelled' -> Oct=400, Nov=160, -60%
        assert same_col_forks[1].execution is not None
        assert same_col_forks[1].execution.before_value == Decimal("400.00")
        assert same_col_forks[1].execution.pct_change == Decimal("-60")

        # Case C: Only testable=False filters + a testable=True filter matching 0 rows -> Holds
        plan_locked_and_noop = _plan(
            SumMetric(op="sum", column="amount"),
            filters=(
                FilterSpec(column="channel", op="neq", values=("bot",), testable=False),
                FilterSpec(
                    column="status",
                    op="not_in",
                    values=("refunded", "cancelled"),
                    testable=False,
                ),
                FilterSpec(column="status", op="neq", values=("nonexistent",), testable=True),
            ),
        )
        rec_c = run_analysis(csv_path, plan_locked_and_noop, VerdictConfig(min_rows=2))
        noop_forks = [f for f in rec_c.forks if f.rule.startswith("filter:")]
        assert len(noop_forks) == 1
        assert noop_forks[0].rule == "filter:status"
        assert noop_forks[0].applied is False
        assert "No effect" in noop_forks[0].reason
        assert rec_c.verdict == Verdict.HOLDS

    def test_rule3_blank_groups_applied_and_skipped(self, tmp_path: Path) -> None:
        """Blank/NULL/whitespace group_by values are labelled 'Unknown' in baseline
        and dropped in the 'blank_groups' fork.
        Oct: East=40, West=60, ''=50, '   '=50 -> baseline=200 (4 rows), dropped=100 (2 rows).
        Nov: East=48, West=72, ''=20, '   '=20 -> baseline=160 (4 rows), dropped=120 (2 rows).
        Baseline = -20%, Fork = +20%, pp_diff = 40 (direction flip) -> Depends.
        """
        csv_with_blanks = _write_csv(
            tmp_path / "blanks.csv",
            ["order_id", "order_date", "region", "amount"],
            [
                {"order_id": "o1", "order_date": _oct(0), "region": "East", "amount": "40.00"},
                {"order_id": "o2", "order_date": _oct(1), "region": "West", "amount": "60.00"},
                {"order_id": "o3", "order_date": _oct(2), "region": "", "amount": "50.00"},
                {"order_id": "o4", "order_date": _oct(3), "region": "   ", "amount": "50.00"},
                {"order_id": "n1", "order_date": _nov(0), "region": "East", "amount": "48.00"},
                {"order_id": "n2", "order_date": _nov(1), "region": "West", "amount": "72.00"},
                {"order_id": "n3", "order_date": _nov(2), "region": "", "amount": "20.00"},
                {"order_id": "n4", "order_date": _nov(3), "region": "   ", "amount": "20.00"},
            ],
        )
        plan = _plan(SumMetric(op="sum", column="amount"), group_by="region")
        rec = run_analysis(csv_with_blanks, plan, VerdictConfig(min_rows=2))

        assert rec.baseline.before_rows == 4
        assert rec.baseline.before_value == Decimal("200.00")
        assert rec.baseline.after_rows == 4
        assert rec.baseline.after_value == Decimal("160.00")
        assert rec.baseline.pct_change == Decimal("-20")
        assert [g.group for g in rec.baseline.groups] == ["East", "Unknown", "West"]
        unknown_grp = next(g for g in rec.baseline.groups if g.group == "Unknown")
        assert unknown_grp.before_rows == 2
        assert unknown_grp.after_rows == 2
        assert unknown_grp.before_value == Decimal("100.00")
        assert unknown_grp.after_value == Decimal("40.00")
        assert unknown_grp.pct_change == Decimal("-60")

        bg_fork = next(f for f in rec.forks if f.rule == "blank_groups")
        assert bg_fork.applied is True
        assert bg_fork.execution is not None
        assert bg_fork.execution.before_rows == 2
        assert bg_fork.execution.before_value == Decimal("100.00")
        assert bg_fork.execution.after_rows == 2
        assert bg_fork.execution.after_value == Decimal("120.00")
        assert bg_fork.execution.pct_change == Decimal("20")
        assert [g.group for g in bg_fork.execution.groups] == ["East", "West"]
        assert bg_fork.pp_diff == Decimal("40")
        assert bg_fork.triggered_depends is True
        assert rec.verdict == Verdict.DEPENDS

        # No blanks in analyzed slice (even with a blank in September outside window) -> skipped
        csv_no_blanks = _write_csv(
            tmp_path / "no_blanks.csv",
            ["order_id", "order_date", "region", "amount"],
            [
                {"order_id": "s1", "order_date": "2026-09-15", "region": "", "amount": "999.00"},
                {"order_id": "o1", "order_date": _oct(0), "region": "East", "amount": "40.00"},
                {"order_id": "o2", "order_date": _oct(1), "region": "West", "amount": "60.00"},
                {"order_id": "n1", "order_date": _nov(0), "region": "East", "amount": "48.00"},
                {"order_id": "n2", "order_date": _nov(1), "region": "West", "amount": "72.00"},
            ],
        )
        rec_clean = run_analysis(csv_no_blanks, plan, VerdictConfig(min_rows=2))
        bg_skipped = next(f for f in rec_clean.forks if f.rule == "blank_groups")
        assert bg_skipped.applied is False
        assert bg_skipped.execution is None
        assert rec_clean.verdict == Verdict.HOLDS

    def test_rule4_count_unit_for_count_and_avg_and_skipped(self, tmp_path: Path) -> None:
        """Multiple line items per order_id:
        Oct: ord-1 has 3 line items (10, 20, 30 -> total 60); ord-2 has 1 line item (40).
             Line-item count = 4, unique orders = 2.
             Row avg = 100 / 4 = 25.00; per-order avg = (60 + 40) / 2 = 50.00.
        Nov: ord-3 (40), ord-4 (40), ord-5 (40).
             Line-item count = 3, unique orders = 3.
             Row avg = 120 / 3 = 40.00; per-order avg = (40 + 40 + 40) / 3 = 40.00.

        - CountMetric: baseline 4->3 (-25%) vs count_unit 2->3 (+50%), pp_diff=75 -> Depends.
        - AvgMetric:   baseline 25->40 (+60%) vs count_unit 50->40 (-20%), pp_diff=80 -> Depends.
        """
        csv_lines = _write_csv(
            tmp_path / "line_items.csv",
            ["order_id", "line_no", "order_date", "region", "amount"],
            [
                {
                    "order_id": "ord-1",
                    "line_no": "1",
                    "order_date": _oct(0),
                    "region": "East",
                    "amount": "10.00",
                },
                {
                    "order_id": "ord-1",
                    "line_no": "2",
                    "order_date": _oct(0),
                    "region": "East",
                    "amount": "20.00",
                },
                {
                    "order_id": "ord-1",
                    "line_no": "3",
                    "order_date": _oct(0),
                    "region": "East",
                    "amount": "30.00",
                },
                {
                    "order_id": "ord-2",
                    "line_no": "1",
                    "order_date": _oct(1),
                    "region": "East",
                    "amount": "40.00",
                },
                {
                    "order_id": "ord-3",
                    "line_no": "1",
                    "order_date": _nov(0),
                    "region": "East",
                    "amount": "40.00",
                },
                {
                    "order_id": "ord-4",
                    "line_no": "1",
                    "order_date": _nov(1),
                    "region": "East",
                    "amount": "40.00",
                },
                {
                    "order_id": "ord-5",
                    "line_no": "1",
                    "order_date": _nov(2),
                    "region": "East",
                    "amount": "40.00",
                },
            ],
        )

        # 1) CountMetric
        rec_cnt = run_analysis(
            csv_lines,
            _plan(CountMetric(op="count"), id_column="order_id"),
            VerdictConfig(min_rows=2),
        )
        assert rec_cnt.baseline.before_value == Decimal("4")
        assert rec_cnt.baseline.after_value == Decimal("3")
        assert rec_cnt.baseline.pct_change == Decimal("-25")

        cu_cnt = next(f for f in rec_cnt.forks if f.rule == "count_unit")
        assert cu_cnt.applied is True
        assert cu_cnt.execution is not None
        assert cu_cnt.execution.before_rows == 2
        assert cu_cnt.execution.after_rows == 3
        assert cu_cnt.execution.before_value == Decimal("2")
        assert cu_cnt.execution.after_value == Decimal("3")
        assert cu_cnt.execution.pct_change == Decimal("50")
        assert cu_cnt.pp_diff == Decimal("75")
        assert cu_cnt.triggered_depends is True
        assert rec_cnt.verdict == Verdict.DEPENDS

        # 2) AvgMetric (also with group_by='region' to verify grouped per-ID aggregation)
        rec_avg = run_analysis(
            csv_lines,
            _plan(AvgMetric(op="avg", column="amount"), id_column="order_id", group_by="region"),
            VerdictConfig(min_rows=2),
        )
        assert rec_avg.baseline.before_rows == 4
        assert rec_avg.baseline.after_rows == 3
        assert rec_avg.baseline.before_value == Decimal("25")
        assert rec_avg.baseline.after_value == Decimal("40")
        assert rec_avg.baseline.pct_change == Decimal("60")

        cu_avg = next(f for f in rec_avg.forks if f.rule == "count_unit")
        assert cu_avg.applied is True
        assert cu_avg.execution is not None
        assert cu_avg.execution.before_rows == 2
        assert cu_avg.execution.after_rows == 3
        assert cu_avg.execution.before_value == Decimal("50")
        assert cu_avg.execution.after_value == Decimal("40")
        assert cu_avg.execution.pct_change == Decimal("-20")
        assert cu_avg.pp_diff == Decimal("80")
        assert cu_avg.triggered_depends is True
        assert len(cu_avg.execution.groups) == 1
        assert cu_avg.execution.groups[0].group == "East"
        assert cu_avg.execution.groups[0].before_value == Decimal("50")
        assert cu_avg.execution.groups[0].after_value == Decimal("40")
        assert cu_avg.execution.groups[0].pct_change == Decimal("-20")
        assert rec_avg.verdict == Verdict.DEPENDS

        # 3) Skipped when IDs do not repeat within either period
        #    (even if 'shared-id' appears once in Oct and once in Nov)
        csv_unique = _write_csv(
            tmp_path / "unique_ids.csv",
            ["order_id", "order_date", "amount"],
            [
                {"order_id": "shared-id", "order_date": _oct(0), "amount": "10.00"},
                {"order_id": "oct-only", "order_date": _oct(1), "amount": "20.00"},
                {"order_id": "shared-id", "order_date": _nov(0), "amount": "15.00"},
                {"order_id": "nov-only", "order_date": _nov(1), "amount": "25.00"},
            ],
        )
        for metric in (CountMetric(op="count"), AvgMetric(op="avg", column="amount")):
            rec_skip = run_analysis(
                csv_unique,
                _plan(metric, id_column="order_id"),
                VerdictConfig(min_rows=2),
            )
            cu_skip = next(f for f in rec_skip.forks if f.rule == "count_unit")
            assert cu_skip.applied is False
            assert cu_skip.execution is None
            assert rec_skip.verdict == Verdict.HOLDS

    def test_rule5_ratio_method_with_zero_denominator_row_edge_case(self, tmp_path: Path) -> None:
        """Oct:
          (75, 100)  -> row ratio 0.75
          (12.5, 10) -> row ratio 1.25
          (22.5, 0)  -> zero denominator!
          Baseline (SUM(num)/SUM(den)): 110 / 110 = 1.0 (3 rows)
          Fork (AVG(num/den), den!=0):  (0.75 + 1.25) / 2 = 1.0 (2 rows)
        Nov:
          (150, 100) -> row ratio 1.50
          (0, 10)    -> row ratio 0.00
          (15, 0)    -> zero denominator!
          Baseline (SUM(num)/SUM(den)): 165 / 110 = 1.5 (3 rows)
          Fork (AVG(num/den), den!=0):  (1.50 + 0.00) / 2 = 0.75 (2 rows)

        Baseline: 1.0 -> 1.5 (+50%)
        Fork:     1.0 -> 0.75 (-25%)
        pp_diff = 75, direction flip -> Depends (without division-by-zero error).
        """
        csv_path = _write_csv(
            tmp_path / "ratio_zero_den.csv",
            ["order_id", "order_date", "revenue", "clicks"],
            [
                {"order_id": "o1", "order_date": _oct(0), "revenue": "75.00", "clicks": "100"},
                {"order_id": "o2", "order_date": _oct(1), "revenue": "12.50", "clicks": "10"},
                {"order_id": "o3", "order_date": _oct(2), "revenue": "22.50", "clicks": "0"},
                {"order_id": "n1", "order_date": _nov(0), "revenue": "150.00", "clicks": "100"},
                {"order_id": "n2", "order_date": _nov(1), "revenue": "0.00", "clicks": "10"},
                {"order_id": "n3", "order_date": _nov(2), "revenue": "15.00", "clicks": "0"},
            ],
        )
        rec = run_analysis(
            csv_path,
            _plan(RatioMetric(op="ratio", numerator="revenue", denominator="clicks")),
            VerdictConfig(min_rows=2),
        )
        assert rec.baseline.before_rows == 3
        assert rec.baseline.after_rows == 3
        assert rec.baseline.before_value == Decimal("1")
        assert rec.baseline.after_value == Decimal("1.5")
        assert rec.baseline.pct_change == Decimal("50")

        rm_fork = next(f for f in rec.forks if f.rule == "ratio_method")
        assert rm_fork.applied is True
        assert rm_fork.execution is not None
        assert rm_fork.execution.before_rows == 2
        assert rm_fork.execution.after_rows == 2
        assert rm_fork.execution.before_value == Decimal("1")
        assert rm_fork.execution.after_value == Decimal("0.75")
        assert rm_fork.execution.pct_change == Decimal("-25")
        assert rm_fork.pp_diff == Decimal("75")
        assert rm_fork.triggered_depends is True
        assert rec.verdict == Verdict.DEPENDS


class TestGroupByBreakdownAndReplay:
    def test_deterministic_group_ordering_exact_values_and_replay(self, tmp_path: Path) -> None:
        """Insert groups in reverse/unsorted order; verify deterministic alphabetical ordering,
        exact per-group values and pct_change, JSON round-trip, and replay tamper detection.
        """
        csv_path = _write_csv(
            tmp_path / "grouped.csv",
            ["order_id", "order_date", "region", "amount"],
            [
                {"order_id": "o1", "order_date": _oct(0), "region": "West", "amount": "200.00"},
                {"order_id": "o2", "order_date": _oct(1), "region": "East", "amount": "100.00"},
                {"order_id": "o3", "order_date": _oct(2), "region": "North", "amount": "50.00"},
                {"order_id": "n1", "order_date": _nov(0), "region": "North", "amount": "50.00"},
                {"order_id": "n2", "order_date": _nov(1), "region": "West", "amount": "250.00"},
                {"order_id": "n3", "order_date": _nov(2), "region": "East", "amount": "80.00"},
            ],
        )
        plan = _plan(SumMetric(op="sum", column="amount"), group_by="region")
        rec = run_analysis(csv_path, plan, VerdictConfig(min_rows=2))

        groups = rec.baseline.groups
        assert [g.group for g in groups] == ["East", "North", "West"]

        by_name = {g.group: g for g in groups}
        assert by_name["East"].before_rows == 1
        assert by_name["East"].after_rows == 1
        assert by_name["East"].before_value == Decimal("100.00")
        assert by_name["East"].after_value == Decimal("80.00")
        assert by_name["East"].pct_change == Decimal("-20")

        assert by_name["North"].before_value == Decimal("50.00")
        assert by_name["North"].after_value == Decimal("50.00")
        assert by_name["North"].pct_change == Decimal("0")

        assert by_name["West"].before_value == Decimal("200.00")
        assert by_name["West"].after_value == Decimal("250.00")
        assert by_name["West"].pct_change == Decimal("25")

        receipt_path = tmp_path / "grouped.forks.json"
        rec.write_json(receipt_path)
        assert Receipt.read_json(receipt_path) == rec

        rep_ok = replay_receipt(receipt_path, csv_path)
        assert rep_ok.matched is True
        assert rep_ok.sha256_matched is True
        assert rep_ok.mismatches == ()

        # Tamper a single group's after_value in the saved receipt -> replay must fail
        tampered_groups = (
            groups[0].model_copy(update={"after_value": Decimal("999.00")}),
            groups[1],
            groups[2],
        )
        tampered = rec.model_copy(
            update={"baseline": rec.baseline.model_copy(update={"groups": tampered_groups})}
        )
        tampered_path = tmp_path / "tampered_group.forks.json"
        tampered.write_json(tampered_path)

        rep_bad = replay_receipt(tampered_path, csv_path)
        assert rep_bad.matched is False
        assert rep_bad.sha256_matched is True
        assert any("Baseline execution record" in m for m in rep_bad.mismatches)


class TestCLIEndToEnd:
    def test_cli_run_with_thresholds_out_and_replay_ok_and_tampered(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """End-to-end CLI test:
        - `forks run` with --plan, --out, --pp-tolerance, --min-meaningful-pp, --min-rows
        - `forks replay` returns 0 on valid receipt+CSV
        - `forks replay` returns 1 on tampered receipt JSON
        - `forks replay` returns 1 on tampered CSV
        """
        dup_row = {"order_id": "n2", "order_date": _nov(1), "region": "East", "amount": "5.00"}
        csv_path = _write_csv(
            tmp_path / "cli_data.csv",
            ["order_id", "order_date", "region", "amount"],
            [
                {"order_id": "o1", "order_date": _oct(0), "region": "East", "amount": "50.00"},
                {"order_id": "o2", "order_date": _oct(1), "region": "West", "amount": "50.00"},
                {"order_id": "n1", "order_date": _nov(0), "region": "West", "amount": "110.00"},
                dup_row,
                dict(dup_row),
            ],
        )
        # Oct = 100, Nov baseline = 120 (+20%), Nov deduped = 115 (+15%), pp_diff = 5.0 pp
        plan = _plan(SumMetric(op="sum", column="amount"), group_by="region")
        plan_path = tmp_path / "plan.json"
        plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")

        receipt_holds_path = tmp_path / "holds.forks.json"
        rc_run_holds = cli_main(
            [
                "run",
                str(csv_path),
                "--plan",
                str(plan_path),
                "--pp-tolerance",
                "6.0",
                "--min-meaningful-pp",
                "0.25",
                "--min-rows",
                "2",
                "--out",
                str(receipt_holds_path),
            ]
        )
        assert rc_run_holds == 0
        out_holds = capsys.readouterr().out
        assert "Verdict: Holds" in out_holds
        assert "Group Breakdown (baseline):" in out_holds
        assert "Receipt written to" in out_holds

        loaded_holds = Receipt.read_json(receipt_holds_path)
        assert loaded_holds.verdict == Verdict.HOLDS
        assert loaded_holds.thresholds == VerdictConfig(
            pp_tolerance=Decimal("6.0"),
            min_meaningful_change_pp=Decimal("0.25"),
            min_rows=2,
        )

        # Tighter --pp-tolerance 2.0 flips same dataset/plan to Depends
        receipt_depends_path = tmp_path / "depends.forks.json"
        rc_run_dep = cli_main(
            [
                "run",
                str(csv_path),
                "--plan",
                str(plan_path),
                "--pp-tolerance",
                "2.0",
                "--min-rows",
                "2",
                "--out",
                str(receipt_depends_path),
            ]
        )
        assert rc_run_dep == 0
        out_dep = capsys.readouterr().out
        assert "Verdict: Depends" in out_dep
        assert Receipt.read_json(receipt_depends_path).verdict == Verdict.DEPENDS

        # Replay unmodified -> exit code 0
        rc_rep_ok = cli_main(["replay", str(receipt_holds_path), str(csv_path)])
        assert rc_rep_ok == 0
        assert "MATCHED" in capsys.readouterr().out

        # Replay tampered receipt -> exit code 1
        tampered_receipt_path = tmp_path / "tampered.forks.json"
        loaded_holds.model_copy(update={"verdict": Verdict.DEPENDS}).write_json(
            tampered_receipt_path
        )
        rc_rep_bad_rec = cli_main(["replay", str(tampered_receipt_path), str(csv_path)])
        assert rc_rep_bad_rec == 1
        assert "MISMATCH" in capsys.readouterr().out

        # Replay tampered CSV -> exit code 1
        csv_path.write_text(
            csv_path.read_text(encoding="utf-8") + "n99,2026-11-20,East,1.00\n",
            encoding="utf-8",
        )
        rc_rep_bad_csv = cli_main(["replay", str(receipt_holds_path), str(csv_path)])
        assert rc_rep_bad_csv == 1
        out_bad_csv = capsys.readouterr().out
        assert "MISMATCH" in out_bad_csv
        assert "SHA-256" in out_bad_csv
