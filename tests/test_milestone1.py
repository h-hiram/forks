from __future__ import annotations

import csv
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import duckdb
import pytest
from pydantic import ValidationError

from forks import __version__ as FORKS_VERSION
from forks.engine.forks import run_analysis
from forks.engine.loader import load_csv
from forks.engine.plan import (
    AnalysisPlan,
    DateRange,
    FilterSpec,
    PlanValidationError,
    SumMetric,
)
from forks.engine.receipt import Receipt, replay_receipt
from forks.engine.verdict import Verdict, VerdictConfig


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _oct_date(day_index: int) -> str:
    return (date(2026, 10, 1) + timedelta(days=day_index % 31)).isoformat()


def _nov_date(day_index: int) -> str:
    return (date(2026, 11, 1) + timedelta(days=day_index % 30)).isoformat()


def _default_plan(*, filters: tuple[FilterSpec, ...] = ()) -> AnalysisPlan:
    return AnalysisPlan(
        metric=SumMetric(op="sum", column="amount"),
        date_column="order_date",
        before=DateRange(start=date(2026, 10, 1), end=date(2026, 10, 31)),
        after=DateRange(start=date(2026, 11, 1), end=date(2026, 11, 30)),
        filters=filters,
    )


class TestHandCalculatedEndToEnd:
    def test_exact_decimal_money_holds_without_duplicates(self, tmp_path: Path) -> None:
        """30 Oct rows of $10.10 (= $303.00) -> 30 Nov rows of $9.09 (= $272.70).
        Exact pct_change = (272.70 - 303.00) / 303.00 * 100 = -10.00%.
        """
        rows: list[dict[str, str]] = []
        for i in range(30):
            rows.append(
                {
                    "order_id": f"oct-{i}",
                    "order_date": _oct_date(i),
                    "amount": "10.10",
                    "status": "completed",
                }
            )
        for i in range(30):
            rows.append(
                {
                    "order_id": f"nov-{i}",
                    "order_date": _nov_date(i),
                    "amount": "9.09",
                    "status": "completed",
                }
            )

        csv_path = _write_csv(
            tmp_path / "clean.csv",
            ["order_id", "order_date", "amount", "status"],
            rows,
        )
        receipt = run_analysis(csv_path, _default_plan())

        assert receipt.baseline.before_rows == 30
        assert receipt.baseline.after_rows == 30
        assert receipt.baseline.before_value == Decimal("303.00")
        assert receipt.baseline.after_value == Decimal("272.70")
        assert receipt.baseline.pct_change == Decimal("-10")
        assert receipt.verdict == Verdict.HOLDS

        assert len(receipt.forks) == 1
        dup_fork = receipt.forks[0]
        assert dup_fork.rule == "duplicates"
        assert dup_fork.applied is False
        assert dup_fork.execution is None

    def test_duplicates_trigger_depends_when_exceeding_pp_tolerance(self, tmp_path: Path) -> None:
        """Oct: 30 unique rows of $10.00 (= $300.00) + 5 exact duplicates (= $350.00, 35 rows).
        Nov: 30 unique rows of $9.00 (= $270.00, 30 rows).
        Baseline pct_change = (270 - 350) / 350 * 100 = -22.857142857...%
        Deduped pct_change  = (270 - 300) / 300 * 100 = -10.0%
        pp_diff = 12.857142857... pp > 2.0 pp -> Depends.
        """
        rows: list[dict[str, str]] = []
        for i in range(30):
            rows.append(
                {
                    "order_id": f"oct-{i}",
                    "order_date": _oct_date(i),
                    "amount": "10.00",
                }
            )
        # 5 exact duplicates of oct-0
        for _ in range(5):
            rows.append(dict(rows[0]))

        for i in range(30):
            rows.append(
                {
                    "order_id": f"nov-{i}",
                    "order_date": _nov_date(i),
                    "amount": "9.00",
                }
            )

        csv_path = _write_csv(
            tmp_path / "dups_depends.csv", ["order_id", "order_date", "amount"], rows
        )
        receipt = run_analysis(
            csv_path, _default_plan(), VerdictConfig(pp_tolerance=Decimal("2.0"))
        )

        assert receipt.baseline.before_rows == 35
        assert receipt.baseline.before_value == Decimal("350.00")
        assert receipt.baseline.after_rows == 30
        assert receipt.baseline.after_value == Decimal("270.00")

        dup_fork = receipt.forks[0]
        assert dup_fork.applied is True
        assert dup_fork.execution is not None
        assert dup_fork.execution.before_rows == 30
        assert dup_fork.execution.before_value == Decimal("300.00")
        assert dup_fork.execution.after_value == Decimal("270.00")
        assert dup_fork.execution.pct_change == Decimal("-10")
        assert dup_fork.pp_diff is not None
        assert dup_fork.pp_diff > Decimal("12.85")
        assert dup_fork.triggered_depends is True
        assert receipt.verdict == Verdict.DEPENDS

    def test_duplicates_within_pp_tolerance_holds_and_respects_threshold(
        self, tmp_path: Path
    ) -> None:
        """Oct: 30 unique rows of $10.00 (= $300.00).
        Nov: 29 unique rows of $9.00 (= $261.00) + 1 unique row of $3.00 (= $264.00 unique)
             + 1 exact duplicate of the $3.00 row (= $267.00 baseline, 31 rows).
        Baseline pct_change = (267 - 300) / 300 * 100 = -11.0% (exact).
        Deduped pct_change  = (264 - 300) / 300 * 100 = -12.0% (exact).
        pp_diff = 1.0 pp (exact).
        With pp_tolerance=2.0 -> Holds; with pp_tolerance=0.5 -> Depends.
        """
        rows: list[dict[str, str]] = []
        for i in range(30):
            rows.append({"order_id": f"oct-{i}", "order_date": _oct_date(i), "amount": "10.00"})
        for i in range(29):
            rows.append({"order_id": f"nov-{i}", "order_date": _nov_date(i), "amount": "9.00"})
        dup_row = {"order_id": "nov-29", "order_date": _nov_date(29), "amount": "3.00"}
        rows.append(dup_row)
        rows.append(dict(dup_row))

        csv_path = _write_csv(
            tmp_path / "dups_small.csv", ["order_id", "order_date", "amount"], rows
        )

        receipt_holds = run_analysis(
            csv_path, _default_plan(), VerdictConfig(pp_tolerance=Decimal("2.0"))
        )
        assert receipt_holds.baseline.pct_change == Decimal("-11")
        assert receipt_holds.forks[0].execution is not None
        assert receipt_holds.forks[0].execution.pct_change == Decimal("-12")
        assert receipt_holds.forks[0].pp_diff == Decimal("1")
        assert receipt_holds.verdict == Verdict.HOLDS

        receipt_depends = run_analysis(
            csv_path, _default_plan(), VerdictConfig(pp_tolerance=Decimal("0.5"))
        )
        assert receipt_depends.forks[0].pp_diff == Decimal("1")
        assert receipt_depends.verdict == Verdict.DEPENDS

    def test_direction_flip_triggers_depends_even_within_pp_tolerance(self, tmp_path: Path) -> None:
        """Oct: 30 unique rows of $10.00 (= $300.00).
        Nov: 29 unique rows of $10.20 (= $295.80) + 1 unique row of $2.70 (= $298.50)
             + 1 exact duplicate of the $2.70 row (= $301.20 baseline).
        Baseline = +0.4% (exact), Deduped = -0.5% (exact), pp_diff = 0.9 pp <= 2.0 pp,
        but direction flipped -> Depends.
        """
        rows: list[dict[str, str]] = []
        for i in range(30):
            rows.append({"order_id": f"oct-{i}", "order_date": _oct_date(i), "amount": "10.00"})
        for i in range(29):
            rows.append({"order_id": f"nov-{i}", "order_date": _nov_date(i), "amount": "10.20"})
        dup_row = {"order_id": "nov-29", "order_date": _nov_date(29), "amount": "2.70"}
        rows.append(dup_row)
        rows.append(dict(dup_row))

        csv_path = _write_csv(tmp_path / "flip.csv", ["order_id", "order_date", "amount"], rows)
        receipt = run_analysis(
            csv_path, _default_plan(), VerdictConfig(pp_tolerance=Decimal("2.0"))
        )

        assert receipt.baseline.pct_change == Decimal("0.4")
        assert receipt.forks[0].execution is not None
        assert receipt.forks[0].execution.pct_change == Decimal("-0.5")
        assert receipt.forks[0].pp_diff == Decimal("0.9")
        assert receipt.verdict == Verdict.DEPENDS
        assert "Direction flipped" in receipt.verdict_reason

    def test_not_enough_data_and_filters_with_testable_flag(self, tmp_path: Path) -> None:
        """20 completed rows in Oct ($200.00) + 10 refunded rows (filtered out),
        30 completed rows in Nov ($300.00).
        With min_rows=30 -> Not enough data; with min_rows=20 -> Holds (+50%).
        """
        rows: list[dict[str, str]] = []
        for i in range(20):
            rows.append(
                {
                    "order_id": f"oct-{i}",
                    "order_date": _oct_date(i),
                    "amount": "10.00",
                    "status": "completed",
                }
            )
        for i in range(10):
            rows.append(
                {
                    "order_id": f"oct-ref-{i}",
                    "order_date": _oct_date(i),
                    "amount": "99.00",
                    "status": "refunded",
                }
            )
        for i in range(30):
            rows.append(
                {
                    "order_id": f"nov-{i}",
                    "order_date": _nov_date(i),
                    "amount": "10.00",
                    "status": "completed",
                }
            )

        csv_path = _write_csv(
            tmp_path / "filtered.csv",
            ["order_id", "order_date", "amount", "status"],
            rows,
        )
        plan = _default_plan(
            filters=(
                FilterSpec(
                    column="status",
                    op="not_in",
                    values=("refunded", "cancelled"),
                    testable=True,
                ),
            )
        )

        receipt_low = run_analysis(csv_path, plan, VerdictConfig(min_rows=30))
        assert receipt_low.baseline.before_rows == 20
        assert receipt_low.baseline.before_value == Decimal("200.00")
        assert receipt_low.baseline.after_rows == 30
        assert receipt_low.baseline.after_value == Decimal("300.00")
        assert receipt_low.verdict == Verdict.NOT_ENOUGH_DATA
        assert receipt_low.plan.filters[0].testable is True

        receipt_ok = run_analysis(csv_path, plan, VerdictConfig(min_rows=20))
        assert receipt_ok.baseline.pct_change == Decimal("50")
        # Because the status filter is marked testable=True, removing it includes 10 x $99
        # refunded rows in Oct ($1190 -> $300 = -74.79%), flipping the verdict to Depends.
        assert receipt_ok.verdict == Verdict.DEPENDS
        status_fork = next(f for f in receipt_ok.forks if f.rule == "filter:status")
        assert status_fork.applied is True
        assert status_fork.triggered_depends is True

        # With testable=False, the filter is locked and not perturbed -> Holds.
        locked_plan = _default_plan(
            filters=(
                FilterSpec(
                    column="status",
                    op="not_in",
                    values=("refunded", "cancelled"),
                    testable=False,
                ),
            )
        )
        receipt_locked = run_analysis(csv_path, locked_plan, VerdictConfig(min_rows=20))
        assert receipt_locked.verdict == Verdict.HOLDS


class TestReceiptAndReplay:
    def test_receipt_records_versions_thresholds_and_replays_cleanly(self, tmp_path: Path) -> None:
        rows = [
            {"order_id": f"oct-{i}", "order_date": _oct_date(i), "amount": "10.00"}
            for i in range(30)
        ] + [
            {"order_id": f"nov-{i}", "order_date": _nov_date(i), "amount": "12.00"}
            for i in range(30)
        ]
        csv_path = _write_csv(tmp_path / "replay.csv", ["order_id", "order_date", "amount"], rows)
        config = VerdictConfig(pp_tolerance=Decimal("1.5"), min_rows=25)
        receipt = run_analysis(csv_path, _default_plan(), config)

        assert receipt.versions.forks == FORKS_VERSION
        assert receipt.versions.duckdb == duckdb.__version__
        assert receipt.thresholds == config
        assert len(receipt.dataset_sha256) == 64

        receipt_path = tmp_path / "receipt.forks.json"
        receipt.write_json(receipt_path)

        reloaded = Receipt.read_json(receipt_path)
        assert reloaded == receipt

        replay_ok = replay_receipt(receipt_path, csv_path)
        assert replay_ok.matched is True
        assert replay_ok.sha256_matched is True
        assert replay_ok.mismatches == ()

        # Mutate dataset -> replay must reject SHA-256 mismatch
        csv_path.write_text(csv_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        replay_bad = replay_receipt(receipt_path, csv_path)
        assert replay_bad.matched is False
        assert replay_bad.sha256_matched is False


class TestPlanValidationAndSecurity:
    def test_rejects_unknown_fields_and_missing_testable(self) -> None:
        with pytest.raises(ValidationError):
            AnalysisPlan.model_validate(
                {
                    "metric": {"op": "sum", "column": "amount"},
                    "date_column": "order_date",
                    "before": {"start": "2026-10-01", "end": "2026-10-31"},
                    "after": {"start": "2026-11-01", "end": "2026-11-30"},
                    "surprise_field": True,
                }
            )

        with pytest.raises(ValidationError):
            FilterSpec.model_validate(
                {"column": "status", "op": "not_in", "values": ["refunded"]}
            )

    def test_rejects_overlapping_periods(self) -> None:
        with pytest.raises(ValidationError):
            AnalysisPlan(
                metric=SumMetric(op="sum", column="amount"),
                date_column="order_date",
                before=DateRange(start=date(2026, 10, 1), end=date(2026, 11, 1)),
                after=DateRange(start=date(2026, 11, 1), end=date(2026, 11, 30)),
            )

    def test_rejects_unknown_or_wrong_type_columns(self, tmp_path: Path) -> None:
        csv_path = _write_csv(
            tmp_path / "types.csv",
            ["order_date", "amount", "region"],
            [{"order_date": "2026-10-01", "amount": "10.00", "region": "west"}],
        )
        bad_col_plan = AnalysisPlan(
            metric=SumMetric(op="sum", column="nonexistent"),
            date_column="order_date",
            before=DateRange(start=date(2026, 10, 1), end=date(2026, 10, 31)),
            after=DateRange(start=date(2026, 11, 1), end=date(2026, 11, 30)),
        )
        with pytest.raises(PlanValidationError, match="Unknown column"):
            run_analysis(csv_path, bad_col_plan)

        non_numeric_plan = AnalysisPlan(
            metric=SumMetric(op="sum", column="region"),
            date_column="order_date",
            before=DateRange(start=date(2026, 10, 1), end=date(2026, 10, 31)),
            after=DateRange(start=date(2026, 11, 1), end=date(2026, 11, 30)),
        )
        with pytest.raises(PlanValidationError, match="must be numeric"):
            run_analysis(csv_path, non_numeric_plan)

    def test_duckdb_external_access_locked_down(self, tmp_path: Path) -> None:
        csv_path = _write_csv(
            tmp_path / "lock.csv",
            ["order_date", "amount"],
            [{"order_date": "2026-10-01", "amount": "10.00"}],
        )
        loaded = load_csv(csv_path)
        try:
            with pytest.raises(duckdb.Error):
                loaded.connection.execute(
                    "SELECT * FROM read_csv_auto(?)", [str(csv_path)]
                )
            with pytest.raises(duckdb.Error):
                loaded.connection.execute("SET enable_external_access = true")
        finally:
            loaded.close()

    def test_rejects_unknown_group_by_and_id_column(
        self, tmp_path: Path
    ) -> None:
        csv_path = _write_csv(
            tmp_path / "m1.csv",
            ["order_id", "order_date", "amount", "region"],
            [
                {
                    "order_id": "1",
                    "order_date": "2026-10-01",
                    "amount": "10.00",
                    "region": "west",
                }
            ],
        )
        with pytest.raises(PlanValidationError, match="Unknown column"):
            run_analysis(
                csv_path,
                AnalysisPlan(
                    metric=SumMetric(op="sum", column="amount"),
                    date_column="order_date",
                    before=DateRange(start=date(2026, 10, 1), end=date(2026, 10, 31)),
                    after=DateRange(start=date(2026, 11, 1), end=date(2026, 11, 30)),
                    group_by="nonexistent_region",
                ),
            )
        with pytest.raises(PlanValidationError, match="Unknown column"):
            run_analysis(
                csv_path,
                AnalysisPlan(
                    metric=SumMetric(op="sum", column="amount"),
                    date_column="order_date",
                    before=DateRange(start=date(2026, 10, 1), end=date(2026, 10, 31)),
                    after=DateRange(start=date(2026, 11, 1), end=date(2026, 11, 30)),
                    id_column="nonexistent_id",
                ),
            )


class TestReviewHardeningEdgeCases:
    def test_null_metric_values_cannot_bypass_min_rows(self, tmp_path: Path) -> None:
        """29 NULL amounts + 1 real amount in Oct must count as 1 row, not 30."""
        rows: list[dict[str, str]] = [
            {"order_id": "oct-0", "order_date": _oct_date(0), "amount": "100.00"}
        ]
        for i in range(1, 30):
            rows.append({"order_id": f"oct-{i}", "order_date": _oct_date(i), "amount": ""})
        for i in range(30):
            rows.append({"order_id": f"nov-{i}", "order_date": _nov_date(i), "amount": "10.00"})

        csv_path = _write_csv(tmp_path / "nulls.csv", ["order_id", "order_date", "amount"], rows)
        receipt = run_analysis(csv_path, _default_plan(), VerdictConfig(min_rows=30))
        assert receipt.baseline.before_rows == 1
        assert receipt.verdict == Verdict.NOT_ENOUGH_DATA
        assert receipt.forks[0].applied is False
        assert receipt.forks[0].triggered_depends is False

    def test_not_in_and_neq_preserve_null_rows(self, tmp_path: Path) -> None:
        """NULL statuses must NOT be silently dropped by status not_in ('refunded')."""
        rows: list[dict[str, str]] = []
        for i in range(15):
            rows.append(
                {
                    "order_id": f"oct-c-{i}",
                    "order_date": _oct_date(i),
                    "amount": "10.00",
                    "status": "completed",
                }
            )
        for i in range(15):
            rows.append(
                {
                    "order_id": f"oct-n-{i}",
                    "order_date": _oct_date(i),
                    "amount": "10.00",
                    "status": "",
                }
            )
        for i in range(5):
            rows.append(
                {
                    "order_id": f"oct-r-{i}",
                    "order_date": _oct_date(i),
                    "amount": "50.00",
                    "status": "refunded",
                }
            )
        for i in range(30):
            rows.append(
                {
                    "order_id": f"nov-{i}",
                    "order_date": _nov_date(i),
                    "amount": "11.00",
                    "status": "completed",
                }
            )

        csv_path = _write_csv(
            tmp_path / "null_status.csv",
            ["order_id", "order_date", "amount", "status"],
            rows,
        )
        plan_not_in = _default_plan(
            filters=(
                FilterSpec(column="status", op="not_in", values=("refunded",), testable=True),
            )
        )
        receipt = run_analysis(csv_path, plan_not_in)
        assert receipt.baseline.before_rows == 30
        assert receipt.baseline.before_value == Decimal("300.00")
        assert receipt.baseline.pct_change == Decimal("10")

        plan_neq = _default_plan(
            filters=(FilterSpec(column="status", op="neq", values=("refunded",), testable=True),)
        )
        receipt_neq = run_analysis(csv_path, plan_neq)
        assert receipt_neq.baseline.before_rows == 30
        assert receipt_neq.baseline.before_value == Decimal("300.00")

    def test_duplicates_outside_date_window_do_not_apply_fork(self, tmp_path: Path) -> None:
        """Exact duplicates in September (outside Oct/Nov window) must not mark fork applied."""
        rows: list[dict[str, str]] = [
            {"order_id": "sep-0", "order_date": "2026-09-15", "amount": "999.00"},
            {"order_id": "sep-0", "order_date": "2026-09-15", "amount": "999.00"},
        ]
        for i in range(30):
            rows.append({"order_id": f"oct-{i}", "order_date": _oct_date(i), "amount": "10.00"})
        for i in range(30):
            rows.append({"order_id": f"nov-{i}", "order_date": _nov_date(i), "amount": "11.00"})

        csv_path = _write_csv(
            tmp_path / "outside_dups.csv", ["order_id", "order_date", "amount"], rows
        )
        receipt = run_analysis(csv_path, _default_plan())
        assert receipt.forks[0].applied is False
        assert "analyzed slice" in receipt.forks[0].reason
        assert receipt.verdict == Verdict.HOLDS

    def test_glob_filename_and_adversarial_column_names(self, tmp_path: Path) -> None:
        """Filenames with glob chars (`[2026]`) and SQLi column names execute safely."""
        weird_col = 'amt"; DROP TABLE "data";--'
        rows: list[dict[str, str]] = []
        for i in range(30):
            rows.append({"order_id": f"oct-{i}", "order_date": _oct_date(i), weird_col: "10.00"})
        for i in range(30):
            rows.append({"order_id": f"nov-{i}", "order_date": _nov_date(i), weird_col: "12.00"})

        csv_path = _write_csv(
            tmp_path / "sales_[2026].csv",
            ["order_id", "order_date", weird_col],
            rows,
        )
        plan = AnalysisPlan(
            metric=SumMetric(op="sum", column=weird_col),
            date_column="order_date",
            before=DateRange(start=date(2026, 10, 1), end=date(2026, 10, 31)),
            after=DateRange(start=date(2026, 11, 1), end=date(2026, 11, 30)),
        )
        receipt = run_analysis(csv_path, plan)
        assert receipt.baseline.before_value == Decimal("300.00")
        assert receipt.baseline.after_value == Decimal("360.00")
        assert receipt.baseline.pct_change == Decimal("20")
        assert receipt.verdict == Verdict.HOLDS

    def test_replay_catches_tampered_verdict_reason(self, tmp_path: Path) -> None:
        rows = [
            {"order_id": f"oct-{i}", "order_date": _oct_date(i), "amount": "10.00"}
            for i in range(30)
        ] + [
            {"order_id": f"nov-{i}", "order_date": _nov_date(i), "amount": "12.00"}
            for i in range(30)
        ]
        csv_path = _write_csv(tmp_path / "tamper.csv", ["order_id", "order_date", "amount"], rows)
        receipt = run_analysis(csv_path, _default_plan())
        receipt_path = tmp_path / "tampered.forks.json"
        tampered = receipt.model_copy(update={"verdict_reason": "Totally fake reason"})
        tampered.write_json(receipt_path)

        result = replay_receipt(receipt_path, csv_path)
        assert result.matched is False
        assert result.sha256_matched is True
        assert any("Verdict reason" in m for m in result.mismatches)

    def test_before_zero_returns_not_enough_data_and_boundary_tolerance_holds(
        self, tmp_path: Path
    ) -> None:
        rows_zero = [
            {"order_id": f"oct-{i}", "order_date": _oct_date(i), "amount": "0.00"}
            for i in range(30)
        ] + [
            {"order_id": f"nov-{i}", "order_date": _nov_date(i), "amount": "10.00"}
            for i in range(30)
        ]
        csv_zero = _write_csv(
            tmp_path / "zero.csv", ["order_id", "order_date", "amount"], rows_zero
        )
        receipt_zero = run_analysis(csv_zero, _default_plan())
        assert receipt_zero.baseline.pct_change is None
        assert receipt_zero.verdict == Verdict.NOT_ENOUGH_DATA

        # Exact boundary: pp_diff == pp_tolerance (1.0 == 1.0) -> Holds
        rows_boundary = [
            {"order_id": f"oct-{i}", "order_date": _oct_date(i), "amount": "10.00"}
            for i in range(30)
        ] + [
            {"order_id": f"nov-{i}", "order_date": _nov_date(i), "amount": "9.00"}
            for i in range(29)
        ]
        dup_row = {"order_id": "nov-29", "order_date": _nov_date(29), "amount": "3.00"}
        rows_boundary.extend([dup_row, dict(dup_row)])
        csv_b = _write_csv(
            tmp_path / "boundary.csv", ["order_id", "order_date", "amount"], rows_boundary
        )
        receipt_b = run_analysis(csv_b, _default_plan(), VerdictConfig(pp_tolerance=Decimal("1.0")))
        assert receipt_b.forks[0].pp_diff == Decimal("1")
        assert receipt_b.verdict == Verdict.HOLDS
