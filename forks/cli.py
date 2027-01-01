from __future__ import annotations

import argparse
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Optional

import duckdb
from pydantic import ValidationError

from forks.engine.forks import run_analysis
from forks.engine.plan import AnalysisPlan, PlanValidationError
from forks.engine.receipt import Receipt, replay_receipt
from forks.engine.verdict import VerdictConfig, fmt_decimal


def _fmt_opt(val: Optional[Decimal], suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{fmt_decimal(val)}{suffix}"


def _print_receipt_summary(receipt: Receipt) -> None:
    b = receipt.baseline
    print(f"Dataset : {receipt.dataset_filename} (sha256={receipt.dataset_sha256[:12]}...)")
    print(f"Metric  : {receipt.plan.metric.op} | Verdict: {receipt.verdict.value}")
    print(f"Reason  : {receipt.verdict_reason}")
    print()
    print(
        f"Baseline: before={_fmt_opt(b.before_value)} ({b.before_rows} rows) -> "
        f"after={_fmt_opt(b.after_value)} ({b.after_rows} rows) | "
        f"change={_fmt_opt(b.pct_change, '%')}"
    )

    if b.groups:
        print("\nGroup Breakdown (baseline):")
        for g in b.groups:
            print(
                f"  - {g.group}: {_fmt_opt(g.before_value)} ({g.before_rows}) -> "
                f"{_fmt_opt(g.after_value)} ({g.after_rows}) | {_fmt_opt(g.pct_change, '%')}"
            )

    print("\nForks:")
    for f in receipt.forks:
        if not f.applied or f.execution is None:
            print(f"  - {f.rule}: skipped ({f.reason})")
        else:
            status = "DEPENDS" if f.triggered_depends else "ok"
            print(
                f"  - {f.rule} [{status}]: change={_fmt_opt(f.execution.pct_change, '%')} "
                f"(pp_diff={_fmt_opt(f.pp_diff)}) | {f.reason}"
            )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="forks",
        description="Deterministic sensitivity testing and verifiable receipts for CSV analyses.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a validated plan JSON against a CSV.")
    run_p.add_argument("csv_path", type=Path, help="Path to the input CSV file.")
    run_p.add_argument("--plan", type=Path, required=True, help="Path to the AnalysisPlan JSON.")
    run_p.add_argument(
        "--pp-tolerance",
        type=Decimal,
        default=Decimal("2.0"),
        help="Percentage-point tolerance (default: 2.0).",
    )
    run_p.add_argument(
        "--min-meaningful-pp",
        type=Decimal,
        default=Decimal("0.5"),
        help="Deadband around 0%% for no meaningful change (default: 0.5).",
    )
    run_p.add_argument(
        "--min-rows",
        type=int,
        default=30,
        help="Minimum non-null metric rows per period (default: 30).",
    )
    run_p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write the verifiable .forks.json receipt.",
    )

    rep_p = sub.add_parser("replay", help="Verify and replay a saved receipt against a CSV.")
    rep_p.add_argument("receipt_path", type=Path, help="Path to the saved receipt JSON.")
    rep_p.add_argument("csv_path", type=Path, help="Path to the CSV file to verify against.")

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "run":
            plan = AnalysisPlan.model_validate_json(args.plan.read_text(encoding="utf-8"))
            config = VerdictConfig(
                pp_tolerance=args.pp_tolerance,
                min_meaningful_change_pp=args.min_meaningful_pp,
                min_rows=args.min_rows,
            )
            receipt = run_analysis(args.csv_path, plan, config)
            _print_receipt_summary(receipt)
            if args.out is not None:
                receipt.write_json(args.out)
                print(f"\nReceipt written to {args.out}")
            return 0

        if args.command == "replay":
            result = replay_receipt(args.receipt_path, args.csv_path)
            if result.matched:
                print(
                    "MATCHED: dataset SHA-256, baseline, forks, and verdict verified bit-for-bit."
                )
                return 0
            print("MISMATCH:")
            for m in result.mismatches:
                print(f"  - {m}")
            return 1
    except (
        FileNotFoundError,
        ValidationError,
        PlanValidationError,
        InvalidOperation,
        duckdb.Error,
        ValueError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    return 2


if __name__ == "__main__":
    sys.exit(main())
