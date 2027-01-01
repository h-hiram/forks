from __future__ import annotations

import csv
import json
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from forks.cli import main as cli_main
from forks.engine.definitions import (
    DefinitionsError,
    DefinitionsFile,
    MetricDefinition,
    apply_definitions_to_plan,
    load_definitions,
    lock_filter_definition,
    save_definitions,
)
from forks.engine.forks import run_analysis
from forks.engine.loader import load_csv
from forks.engine.pii import scan_pii_and_sanitize
from forks.engine.plan import (
    AnalysisPlan,
    AvgMetric,
    DateRange,
    FilterSpec,
    SumMetric,
)
from forks.engine.planner import PlannerError, ask_csv, extract_plan_json
from forks.engine.receipt import Receipt, replay_receipt
from forks.engine.root_cause import analyze_root_cause
from forks.engine.verdict import PeriodSummary, Verdict, VerdictConfig, fmt_decimal


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _oct(i: int) -> str:
    return (date(2026, 10, 1) + timedelta(days=i % 31)).isoformat()


def _nov(i: int) -> str:
    return (date(2026, 11, 1) + timedelta(days=i % 30)).isoformat()


class _StubLLMClient:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[tuple[str, str]] = []

    def complete(self, *, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self.response


class TestDefinitionsYaml:
    def test_save_and_load_definitions_roundtrip(self, tmp_path: Path) -> None:
        defs = DefinitionsFile(
            version="1.0",
            metrics={
                "net_revenue": MetricDefinition(
                    metric=SumMetric(op="sum", column="amount"),
                    default_filters=(
                        FilterSpec(
                            column="status",
                            op="not_in",
                            values=("refunded", "cancelled"),
                            testable=False,
                        ),
                    ),
                    description="Net revenue excluding refunds and cancellations.",
                )
            },
            locked_filters=(
                FilterSpec(
                    column="status",
                    op="not_in",
                    values=("refunded",),
                    testable=False,
                ),
            ),
        )
        defs_path = tmp_path / "nested" / "definitions.yaml"
        save_definitions(defs, defs_path)
        loaded = load_definitions(defs_path)
        assert loaded == defs

    def test_load_definitions_edge_cases(self, tmp_path: Path) -> None:
        empty_yaml = tmp_path / "empty.yaml"
        empty_yaml.write_text("", encoding="utf-8")
        assert load_definitions(empty_yaml) == DefinitionsFile()

        list_yaml = tmp_path / "list.yaml"
        list_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
        with pytest.raises(DefinitionsError, match="Expected a YAML mapping"):
            load_definitions(list_yaml)

        with pytest.raises(FileNotFoundError):
            load_definitions(tmp_path / "missing.yaml")

    def test_lock_filter_definition_forces_untestable_and_is_idempotent(self) -> None:
        base = DefinitionsFile()
        flt_testable = FilterSpec(
            column="status", op="not_in", values=("refunded",), testable=True
        )

        once = lock_filter_definition(base, flt_testable)
        assert base.locked_filters == ()
        assert len(once.locked_filters) == 1
        assert once.locked_filters[0].testable is False
        assert once.locked_filters[0].column == "status"
        assert once.locked_filters[0].values == ("refunded",)

        # Calling again with testable=True or testable=False must not duplicate.
        twice = lock_filter_definition(once, flt_testable)
        thrice = lock_filter_definition(
            twice, flt_testable.model_copy(update={"testable": False})
        )
        assert twice == once
        assert thrice == once

    def test_apply_definitions_upgrades_matching_and_adds_new_locked_filters(self) -> None:
        plan = AnalysisPlan(
            metric=SumMetric(op="sum", column="amount"),
            date_column="order_date",
            before=DateRange(start=date(2026, 10, 1), end=date(2026, 10, 31)),
            after=DateRange(start=date(2026, 11, 1), end=date(2026, 11, 30)),
            filters=(
                FilterSpec(
                    column="status", op="not_in", values=("refunded",), testable=True
                ),
            ),
        )
        defs = DefinitionsFile(
            locked_filters=(
                FilterSpec(
                    column="status", op="not_in", values=("refunded",), testable=True
                ),
                FilterSpec(
                    column="region", op="neq", values=("Test",), testable=False
                ),
            )
        )

        updated, applied = apply_definitions_to_plan(plan, defs)
        assert applied == ("locked_filter:status:not_in", "locked_filter:region:neq")
        assert len(updated.filters) == 2
        assert updated.filters[0] == FilterSpec(
            column="status", op="not_in", values=("refunded",), testable=False
        )
        assert updated.filters[1] == FilterSpec(
            column="region", op="neq", values=("Test",), testable=False
        )

    def test_locked_definition_suppresses_filter_fork_and_works_via_cli(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Completed rows grow +20% (50 -> 60).
        # Refunded rows only appear in October (amount=50), so including refunds flips
        # overall change from +20% to -40% (100 -> 60) -> DEPENDS when testable=True.
        rows = (
            [
                {"order_date": _oct(i), "amount": "10.00", "status": "completed"}
                for i in range(5)
            ]
            + [{"order_date": "2026-10-15", "amount": "50.00", "status": "refunded"}]
            + [
                {"order_date": _nov(i), "amount": "12.00", "status": "completed"}
                for i in range(5)
            ]
        )
        csv_path = _write_csv(
            tmp_path / "orders.csv", ["order_date", "amount", "status"], rows
        )
        plan = AnalysisPlan(
            metric=SumMetric(op="sum", column="amount"),
            date_column="order_date",
            before=DateRange(start=date(2026, 10, 1), end=date(2026, 10, 31)),
            after=DateRange(start=date(2026, 11, 1), end=date(2026, 11, 30)),
            filters=(
                FilterSpec(
                    column="status", op="not_in", values=("refunded",), testable=True
                ),
            ),
        )
        cfg = VerdictConfig(min_rows=5)

        # Without definitions: testable filter triggers DEPENDS.
        unlocked = run_analysis(csv_path, plan, cfg)
        assert unlocked.verdict == Verdict.DEPENDS
        assert unlocked.applied_definitions == ()
        status_fork = next(f for f in unlocked.forks if f.rule == "filter:status")
        assert status_fork.applied is True
        assert status_fork.triggered_depends is True

        # With locked definition: filter is locked, no filter:status fork, verdict HOLDS.
        defs = lock_filter_definition(
            DefinitionsFile(),
            FilterSpec(column="status", op="not_in", values=("refunded",), testable=True),
        )
        locked = run_analysis(csv_path, plan, cfg, definitions=defs)
        assert locked.verdict == Verdict.HOLDS
        assert locked.applied_definitions == ("locked_filter:status:not_in",)
        assert locked.plan.filters[0].testable is False
        assert all(f.rule != "filter:status" for f in locked.forks)
        assert locked.baseline.before_value == Decimal("50.00")
        assert locked.baseline.after_value == Decimal("60.00")
        assert locked.baseline.pct_change == Decimal("20")

        # CLI --definitions end-to-end check + receipt replay.
        plan_path = tmp_path / "plan.json"
        plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        defs_path = tmp_path / "definitions.yaml"
        save_definitions(defs, defs_path)
        receipt_path = tmp_path / "out.forks.json"

        rc = cli_main(
            [
                "run",
                str(csv_path),
                "--plan",
                str(plan_path),
                "--definitions",
                str(defs_path),
                "--min-rows",
                "5",
                "--out",
                str(receipt_path),
            ]
        )
        out = capsys.readouterr().out
        assert rc == 0
        assert "Defs    : locked_filter:status:not_in" in out
        assert "Verdict: Holds" in out

        saved = Receipt.read_json(receipt_path)
        assert saved.applied_definitions == ("locked_filter:status:not_in",)
        assert saved.verdict == Verdict.HOLDS

        replay = replay_receipt(receipt_path, csv_path)
        assert replay.matched is True
        assert replay.sha256_matched is True


class TestRootCauseAndSimpsonsParadox:
    def test_sum_segment_drivers_math_and_deterministic_sorting(
        self, tmp_path: Path
    ) -> None:
        # Hand-calculated totals (5 rows per group per period):
        #   West : 100 -> 250 (delta = +150, pct = +150%, contrib = +100%)
        #   Alpha: 100 ->  50 (delta =  -50, pct =  -50%, contrib = -33.333...%)
        #   Beta :  50 -> 100 (delta =  +50, pct = +100%, contrib = +33.333...%)
        #   East : 100 -> 100 (delta =    0, pct =    0%, contrib =    0%)
        # Overall: 350 -> 500 (total_delta = +150)
        # Tie on abs(delta) == 50 between Alpha and Beta -> Alpha precedes Beta (group ASC).
        specs = [
            ("West", "20.00", "50.00"),
            ("Alpha", "20.00", "10.00"),
            ("Beta", "10.00", "20.00"),
            ("East", "20.00", "20.00"),
        ]
        rows: list[dict[str, str]] = []
        for grp, b_amt, a_amt in specs:
            for i in range(5):
                rows.append({"order_date": _oct(i), "amount": b_amt, "region": grp})
                rows.append({"order_date": _nov(i), "amount": a_amt, "region": grp})

        csv_path = _write_csv(
            tmp_path / "drivers.csv", ["order_date", "amount", "region"], rows
        )
        plan = AnalysisPlan(
            metric=SumMetric(op="sum", column="amount"),
            date_column="order_date",
            before=DateRange(start=date(2026, 10, 1), end=date(2026, 10, 31)),
            after=DateRange(start=date(2026, 11, 1), end=date(2026, 11, 30)),
            group_by="region",
        )
        receipt = run_analysis(csv_path, plan, VerdictConfig(min_rows=5))
        assert receipt.baseline.before_value == Decimal("350.00")
        assert receipt.baseline.after_value == Decimal("500.00")

        rc = receipt.root_cause
        assert rc is not None
        assert rc.simpsons_paradox is False
        assert rc.simpsons_paradox_reason is None

        assert [d.group for d in rc.top_drivers] == ["West", "Alpha", "Beta", "East"]
        west, alpha, beta, east = rc.top_drivers

        assert west.delta == Decimal("150.00")
        assert west.contribution_pct == Decimal("100")

        assert alpha.delta == Decimal("-50.00")
        assert alpha.contribution_pct is not None
        assert alpha.contribution_pct.quantize(Decimal("0.01")) == Decimal("-33.33")

        assert beta.delta == Decimal("50.00")
        assert beta.contribution_pct is not None
        assert beta.contribution_pct.quantize(Decimal("0.01")) == Decimal("33.33")

        assert east.delta == Decimal("0.00")
        assert east.contribution_pct == Decimal("0")

    def test_true_simpsons_paradox_overall_up_both_segments_down(
        self, tmp_path: Path
    ) -> None:
        # True Simpson's paradox with AVG(score):
        # Before (Oct): 9 Budget @ 10 + 1 Enterprise @ 100 -> overall avg = 190/10 = 19.0
        # After  (Nov): 1 Budget @  8 + 9 Enterprise @  90 -> overall avg = 818/10 = 81.8
        # Overall goes UP (+330.53%), while BOTH segments go DOWN:
        #   Budget     : 10 -> 8  (-20%)
        #   Enterprise : 100 -> 90 (-10%)
        rows = (
            [
                {"order_date": _oct(i), "score": "10", "segment": "Budget"}
                for i in range(9)
            ]
            + [{"order_date": "2026-10-20", "score": "100", "segment": "Enterprise"}]
            + [{"order_date": "2026-11-01", "score": "8", "segment": "Budget"}]
            + [
                {"order_date": _nov(i), "score": "90", "segment": "Enterprise"}
                for i in range(9)
            ]
        )
        csv_path = _write_csv(
            tmp_path / "simpson_up.csv", ["order_date", "score", "segment"], rows
        )
        plan = AnalysisPlan(
            metric=AvgMetric(op="avg", column="score"),
            date_column="order_date",
            before=DateRange(start=date(2026, 10, 1), end=date(2026, 10, 31)),
            after=DateRange(start=date(2026, 11, 1), end=date(2026, 11, 30)),
            group_by="segment",
        )
        receipt = run_analysis(csv_path, plan, VerdictConfig(min_rows=5))
        assert receipt.baseline.before_value == Decimal("19")
        assert receipt.baseline.after_value == Decimal("81.8")
        assert receipt.baseline.pct_change is not None
        assert receipt.baseline.pct_change > Decimal("330")

        rc = receipt.root_cause
        assert rc is not None
        assert rc.simpsons_paradox is True
        assert rc.simpsons_paradox_reason is not None
        assert "Simpson's paradox detected" in rc.simpsons_paradox_reason
        assert "decreased individually" in rc.simpsons_paradox_reason

        by_group = {d.group: d for d in rc.top_drivers}
        assert by_group["Budget"].pct_change == Decimal("-20")
        assert by_group["Enterprise"].pct_change == Decimal("-10")
        # contribution_pct is only defined for additive sum metrics.
        assert all(d.contribution_pct is None for d in rc.top_drivers)

    def test_true_simpsons_paradox_overall_down_both_segments_up(
        self, tmp_path: Path
    ) -> None:
        # Reverse Simpson's paradox:
        # Before (Oct): 1 Budget @  8 + 9 Enterprise @  90 -> overall avg = 81.8
        # After  (Nov): 9 Budget @ 10 + 1 Enterprise @ 100 -> overall avg = 19.0 (-76.77%)
        # Both segments individually go UP: Budget (+25%), Enterprise (+11.11%).
        rows = (
            [{"order_date": "2026-10-01", "score": "8", "segment": "Budget"}]
            + [
                {"order_date": _oct(i), "score": "90", "segment": "Enterprise"}
                for i in range(9)
            ]
            + [
                {"order_date": _nov(i), "score": "10", "segment": "Budget"}
                for i in range(9)
            ]
            + [{"order_date": "2026-11-20", "score": "100", "segment": "Enterprise"}]
        )
        csv_path = _write_csv(
            tmp_path / "simpson_down.csv", ["order_date", "score", "segment"], rows
        )
        plan = AnalysisPlan(
            metric=AvgMetric(op="avg", column="score"),
            date_column="order_date",
            before=DateRange(start=date(2026, 10, 1), end=date(2026, 10, 31)),
            after=DateRange(start=date(2026, 11, 1), end=date(2026, 11, 30)),
            group_by="segment",
        )
        receipt = run_analysis(csv_path, plan, VerdictConfig(min_rows=5))
        assert receipt.baseline.pct_change is not None
        assert receipt.baseline.pct_change < Decimal("-70")

        rc = receipt.root_cause
        assert rc is not None
        assert rc.simpsons_paradox is True
        assert rc.simpsons_paradox_reason is not None
        assert "increased individually" in rc.simpsons_paradox_reason

    def test_non_paradox_same_direction_and_empty_groups(self, tmp_path: Path) -> None:
        rows = (
            [
                {"order_date": _oct(i), "score": "10", "segment": "Budget"}
                for i in range(5)
            ]
            + [
                {"order_date": _oct(i), "score": "100", "segment": "Enterprise"}
                for i in range(5)
            ]
            + [
                {"order_date": _nov(i), "score": "15", "segment": "Budget"}
                for i in range(5)
            ]
            + [
                {"order_date": _nov(i), "score": "120", "segment": "Enterprise"}
                for i in range(5)
            ]
        )
        csv_path = _write_csv(
            tmp_path / "no_paradox.csv", ["order_date", "score", "segment"], rows
        )
        plan = AnalysisPlan(
            metric=AvgMetric(op="avg", column="score"),
            date_column="order_date",
            before=DateRange(start=date(2026, 10, 1), end=date(2026, 10, 31)),
            after=DateRange(start=date(2026, 11, 1), end=date(2026, 11, 30)),
            group_by="segment",
        )
        receipt = run_analysis(csv_path, plan, VerdictConfig(min_rows=5))
        assert receipt.root_cause is not None
        assert receipt.root_cause.simpsons_paradox is False
        assert receipt.root_cause.simpsons_paradox_reason is None

        empty_rc = analyze_root_cause(
            baseline=PeriodSummary(
                before_rows=5,
                after_rows=5,
                before_value=Decimal("10"),
                after_value=Decimal("12"),
                pct_change=Decimal("20"),
            ),
            groups=(),
            metric_op="sum",
            config=VerdictConfig(min_rows=5),
        )
        assert empty_rc is None


class TestPiiScanningAndCli:
    def test_name_and_value_pii_detection_and_safe_column_preservation(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # 4532-0151-1283-0366 is Luhn-valid (check sum = 50 % 10 == 0).
        # 4532-0151-1283-0367 is Luhn-invalid (check sum = 51 % 10 == 1).
        rows = [
            {
                "order_date": "2026-10-01",
                "amount": "10.00",
                "status": "completed",
                "region": "West",
                "email": "u1@example.com",
                "phone": "555-123-4567",
                "ssn": "000-00-0001",
                "contact_info": "alice@example.com",
                "order_code": "4532-0151-1283-0367",
            },
            {
                "order_date": "2026-10-15",
                "amount": "20.00",
                "status": "refunded",
                "region": "East",
                "email": "u2@example.com",
                "phone": "555-123-4568",
                "ssn": "000-00-0002",
                "contact_info": "+1-415-555-0199",
                "order_code": "ORD-0002",
            },
            {
                "order_date": "2026-10-28",
                "amount": "30.00",
                "status": "completed",
                "region": "West",
                "email": "u3@example.com",
                "phone": "555-123-4569",
                "ssn": "000-00-0003",
                "contact_info": "123-45-6789",
                "order_code": "ORD-0003",
            },
            {
                "order_date": "2026-11-02",
                "amount": "40.00",
                "status": "completed",
                "region": "East",
                "email": "u4@example.com",
                "phone": "555-123-4570",
                "ssn": "000-00-0004",
                "contact_info": "4532-0151-1283-0366",
                "order_code": "ORD-0004",
            },
            {
                "order_date": "2026-11-05",
                "amount": "50.00",
                "status": "refunded",
                "region": "West",
                "email": "u5@example.com",
                "phone": "555-123-4571",
                "ssn": "000-00-0005",
                "contact_info": "192.168.10.42",
                "order_code": "ORD-0005",
            },
        ]
        csv_path = _write_csv(
            tmp_path / "pii_data.csv",
            [
                "order_date",
                "amount",
                "status",
                "region",
                "email",
                "phone",
                "ssn",
                "contact_info",
                "order_code",
            ],
            rows,
        )

        loaded = load_csv(csv_path)
        try:
            sanitized = scan_pii_and_sanitize(loaded)
        finally:
            loaded.close()

        cols = {c.name: c for c in sanitized.columns}
        warnings = {w.column: w for w in sanitized.pii_warnings}

        # Name-flagged PII columns
        for col_name, expected_type in [
            ("email", "email"),
            ("phone", "phone"),
            ("ssn", "ssn"),
        ]:
            assert cols[col_name].pii_flagged is True
            assert cols[col_name].low_cardinality_values == ()
            assert warnings[col_name].matched_by_name is True
            assert expected_type in warnings[col_name].pii_types

        # Value-flagged innocently-named column
        assert cols["contact_info"].pii_flagged is True
        assert cols["contact_info"].low_cardinality_values == ()
        assert warnings["contact_info"].matched_by_name is False
        assert warnings["contact_info"].matched_rows == 5
        assert warnings["contact_info"].pii_types == (
            "credit_card",
            "email",
            "ip_address",
            "phone",
            "ssn",
        )

        # Luhn-invalid number must not trigger credit_card PII
        assert cols["order_code"].pii_flagged is False
        assert "order_code" not in warnings

        # Safe categorical columns retain low-cardinality values
        assert cols["status"].pii_flagged is False
        assert cols["status"].low_cardinality_values == ("completed", "refunded")
        assert cols["region"].pii_flagged is False
        assert cols["region"].low_cardinality_values == ("East", "West")

        # Temporal column retains min_date / max_date
        assert cols["order_date"].pii_flagged is False
        assert cols["order_date"].min_date == "2026-10-01"
        assert cols["order_date"].max_date == "2026-11-05"

        # CLI scan-pii subcommand
        rc = cli_main(["scan-pii", str(csv_path)])
        out = capsys.readouterr().out
        assert rc == 0
        assert "Dataset: pii_data.csv (5 rows)" in out
        assert "PII Warnings:" in out
        assert "contact_info" in out
        assert "email" in out

    def test_cli_scan_pii_clean_dataset(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        csv_path = _write_csv(
            tmp_path / "clean.csv",
            ["order_date", "amount", "region"],
            [{"order_date": "2026-10-01", "amount": "10.00", "region": "West"}],
        )
        rc = cli_main(["scan-pii", str(csv_path)])
        out = capsys.readouterr().out
        assert rc == 0
        assert "PII Warnings: none" in out


class TestPlannerAskCsv:
    def _build_sales_with_pii_csv(self, path: Path) -> Path:
        rows: list[dict[str, str]] = []
        # 5 rows in Oct (West: 3*10=30, East: 2*10=20 -> total 50)
        # 5 rows in Nov (West: 3*20=60, East: 2*15=30 -> total 90)
        # Overall change: (90 - 50) / 50 * 100 = +80%
        # Top driver: West (delta = +30, contrib = 30/40*100 = 75%)
        pii_values = [
            "secret.user@corp.example",
            "123-45-6789",
            "4532-0151-1283-0366",
            "+1-415-555-0199",
            "192.168.10.42",
        ]
        for i in range(5):
            region = "West" if i < 3 else "East"
            rows.append(
                {
                    "order_date": _oct(i),
                    "amount": "10.00",
                    "status": "completed",
                    "region": region,
                    "email": f"buyer{i}@private.example",
                    "contact_info": pii_values[i],
                    "raw_note": f"unique-raw-row-token-oct-{i:02d}-" + ("x" * 25),
                }
            )
        for i in range(5):
            region = "West" if i < 3 else "East"
            amt = "20.00" if region == "West" else "15.00"
            rows.append(
                {
                    "order_date": _nov(i),
                    "amount": amt,
                    "status": "completed",
                    "region": region,
                    "email": f"novbuyer{i}@private.example",
                    "contact_info": pii_values[i],
                    "raw_note": f"unique-raw-row-token-nov-{i:02d}-" + ("y" * 25),
                }
            )
        return _write_csv(
            path,
            [
                "order_date",
                "amount",
                "status",
                "region",
                "email",
                "contact_info",
                "raw_note",
            ],
            rows,
        )

    def _valid_plan_dict(self) -> dict[str, object]:
        return {
            "metric": {"op": "sum", "column": "amount"},
            "date_column": "order_date",
            "before": {"start": "2026-10-01", "end": "2026-10-31"},
            "after": {"start": "2026-11-01", "end": "2026-11-30"},
            "group_by": "region",
            "filters": [],
        }

    def test_ask_csv_plain_json_redacts_pii_and_raw_rows_and_matches_receipt(
        self, tmp_path: Path
    ) -> None:
        csv_path = self._build_sales_with_pii_csv(tmp_path / "sales_pii.csv")
        stub = _StubLLMClient(json.dumps(self._valid_plan_dict()))

        result = ask_csv(
            csv_path,
            "How did total revenue change from Oct to Nov by region?",
            stub,
            config=VerdictConfig(min_rows=5),
        )

        assert len(stub.calls) == 1
        sys_prompt, usr_prompt = stub.calls[0]
        combined = sys_prompt + "\n" + usr_prompt

        # Prove NO PII cell values and NO raw row tokens leaked into either prompt.
        for forbidden in [
            "buyer0@private.example",
            "novbuyer0@private.example",
            "secret.user@corp.example",
            "123-45-6789",
            "4532-0151-1283-0366",
            "+1-415-555-0199",
            "192.168.10.42",
            "unique-raw-row-token-oct-00",
            "unique-raw-row-token-nov-00",
        ]:
            assert forbidden not in combined

        # Safe schema metadata IS present in the user prompt.
        assert "PII_FLAGGED (values redacted)" in usr_prompt
        assert "range=2026-10-01..2026-11-05" in usr_prompt
        assert "values=['East', 'West']" in usr_prompt

        # Exact receipt values & deterministic summary checks.
        assert result.receipt.baseline.before_value == Decimal("50.00")
        assert result.receipt.baseline.after_value == Decimal("90.00")
        assert result.receipt.baseline.pct_change == Decimal("80")
        assert result.receipt.verdict == Verdict.HOLDS

        assert result.receipt.baseline.pct_change is not None
        expected_pct = fmt_decimal(result.receipt.baseline.pct_change)
        assert f"Verdict: {result.receipt.verdict.value}" in result.summary
        assert f"Baseline (sum): {expected_pct}% (5 before rows -> 5 after rows)." in result.summary
        assert "Top segment driver: 'West' (delta=30 (75% of total change))." in result.summary
        assert len(result.pii_warnings) == 2  # email + contact_info

    def test_ask_csv_accepts_markdown_fenced_json(self, tmp_path: Path) -> None:
        csv_path = self._build_sales_with_pii_csv(tmp_path / "sales_fenced.csv")
        fenced = (
            "Here is the requested plan:\n```json\n"
            + json.dumps(self._valid_plan_dict(), indent=2)
            + "\n```\nLet me know if you need anything else."
        )
        stub = _StubLLMClient(fenced)

        result = ask_csv(
            csv_path,
            "Compare Oct vs Nov revenue by region",
            stub,
            config=VerdictConfig(min_rows=5),
        )
        assert result.receipt.baseline.pct_change == Decimal("80")
        assert result.receipt.verdict == Verdict.HOLDS

    def test_planner_rejects_extra_fields_and_invalid_responses(
        self, tmp_path: Path
    ) -> None:
        csv_path = self._build_sales_with_pii_csv(tmp_path / "sales_bad.csv")

        # 1. Extra forbidden field
        bad_extra = dict(self._valid_plan_dict())
        bad_extra["sql"] = "SELECT * FROM data"
        with pytest.raises(PlannerError, match="invalid AnalysisPlan"):
            ask_csv(
                csv_path,
                "Show revenue",
                _StubLLMClient(json.dumps(bad_extra)),
                config=VerdictConfig(min_rows=5),
            )

        # 2. No JSON object at all
        with pytest.raises(PlannerError, match="did not contain a JSON object"):
            extract_plan_json("Sorry, I cannot answer that.")

        with pytest.raises(PlannerError, match="did not contain a JSON object"):
            ask_csv(
                csv_path,
                "Show revenue",
                _StubLLMClient("No JSON here"),
                config=VerdictConfig(min_rows=5),
            )

        # 3. Invalid period order (overlapping before/after)
        bad_periods = dict(self._valid_plan_dict())
        bad_periods["before"] = {"start": "2026-10-01", "end": "2026-11-05"}
        bad_periods["after"] = {"start": "2026-11-01", "end": "2026-11-30"}
        with pytest.raises(PlannerError, match="invalid AnalysisPlan"):
            ask_csv(
                csv_path,
                "Show revenue",
                _StubLLMClient(json.dumps(bad_periods)),
                config=VerdictConfig(min_rows=5),
            )
