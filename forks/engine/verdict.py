from __future__ import annotations

import decimal
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

# Fixed local Decimal context so percentage math is 100% deterministic
# regardless of process-global decimal.getcontext() settings.
DECIMAL_PREC = 28
DECIMAL_ROUNDING = decimal.ROUND_HALF_EVEN


class Verdict(str, Enum):
    HOLDS = "Holds"
    DEPENDS = "Depends"
    NOT_ENOUGH_DATA = "Not enough data"


class VerdictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    pp_tolerance: Decimal = Field(
        default=Decimal("2.0"),
        ge=Decimal("0"),
        description=(
            "Maximum allowed shift in percentage points before a finding becomes 'Depends'."
        ),
    )
    min_meaningful_change_pp: Decimal = Field(
        default=Decimal("0.5"),
        ge=Decimal("0"),
        description=(
            "Deadband around 0%: if both baseline and fork are strictly within +/- this "
            "threshold, a sign change (e.g. +0.1% vs -0.1%) is treated as no meaningful change."
        ),
    )
    min_rows: int = Field(
        default=30,
        ge=1,
        description=(
            "Minimum non-null metric rows required in each of the before and after periods."
        ),
    )


@dataclass(frozen=True)
class PeriodSummary:
    before_rows: int
    after_rows: int
    before_value: Optional[Decimal]
    after_value: Optional[Decimal]
    pct_change: Optional[Decimal]


@dataclass(frozen=True)
class ForkEvaluation:
    rule: str
    applied: bool
    summary: Optional[PeriodSummary]
    pp_diff: Optional[Decimal]
    triggered_depends: bool
    reason: str
    within_deadband: bool = False


@dataclass(frozen=True)
class VerdictDecision:
    verdict: Verdict
    reason: str


def fmt_decimal(value: Decimal) -> str:
    """Format Decimal cleanly without truncating tight tolerances (e.g. 0.004 stays '0.004')."""
    normalized = value.normalize()
    if normalized == Decimal("0"):
        return "0"
    return f"{normalized:f}"


def compute_pct_change(
    before_value: Optional[Decimal],
    after_value: Optional[Decimal],
) -> Optional[Decimal]:
    """Compute exact Decimal percentage change from before_value to after_value
    using a pinned local Decimal context.

    Returns None if either period has no value or before_value is zero.
    """
    if before_value is None or after_value is None:
        return None
    if before_value == Decimal("0"):
        return None
    with decimal.localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        ctx.rounding = DECIMAL_ROUNDING
        return ((after_value - before_value) / abs(before_value)) * Decimal("100")


def _directions_flip(base_pct: Decimal, fork_pct: Decimal) -> bool:
    """Return True on strict sign reversal (> 0 <-> < 0).
    Shifts to/from 0% are governed by pp_tolerance.
    """
    return (base_pct > Decimal("0") and fork_pct < Decimal("0")) or (
        base_pct < Decimal("0") and fork_pct > Decimal("0")
    )


def evaluate_fork(
    *,
    rule: str,
    baseline: PeriodSummary,
    fork_summary: PeriodSummary,
    config: VerdictConfig,
) -> ForkEvaluation:
    """Compare a single applied fork against baseline using percentage-point tolerance."""
    if baseline.pct_change is None:
        return ForkEvaluation(
            rule=rule,
            applied=True,
            summary=fork_summary,
            pp_diff=None,
            triggered_depends=False,
            reason="Baseline percentage change is undefined.",
        )

    if fork_summary.before_rows < config.min_rows or fork_summary.after_rows < config.min_rows:
        return ForkEvaluation(
            rule=rule,
            applied=True,
            summary=fork_summary,
            pp_diff=None,
            triggered_depends=True,
            reason=(
                f"Rule '{rule}' reduced row count below min_rows={config.min_rows} "
                f"(before={fork_summary.before_rows}, after={fork_summary.after_rows})."
            ),
        )

    if fork_summary.pct_change is None:
        if fork_summary.after_value is None:
            undef_detail = "empty or zero-denominator after period"
        else:
            undef_detail = "zero or empty before period"
        return ForkEvaluation(
            rule=rule,
            applied=True,
            summary=fork_summary,
            pp_diff=None,
            triggered_depends=True,
            reason=f"Rule '{rule}' made percentage change undefined ({undef_detail}).",
        )

    with decimal.localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        ctx.rounding = DECIMAL_ROUNDING
        pp_diff = abs(fork_summary.pct_change - baseline.pct_change)

    both_in_deadband = (
        abs(baseline.pct_change) < config.min_meaningful_change_pp
        and abs(fork_summary.pct_change) < config.min_meaningful_change_pp
    )
    if both_in_deadband and pp_diff <= config.pp_tolerance:
        return ForkEvaluation(
            rule=rule,
            applied=True,
            summary=fork_summary,
            pp_diff=pp_diff,
            triggered_depends=False,
            within_deadband=True,
            reason=(
                f"No meaningful change under '{rule}': baseline "
                f"{fmt_decimal(baseline.pct_change)}% vs fork "
                f"{fmt_decimal(fork_summary.pct_change)}% "
                f"(both within +/-{fmt_decimal(config.min_meaningful_change_pp)} pp deadband)."
            ),
        )

    flipped = (not both_in_deadband) and _directions_flip(
        baseline.pct_change, fork_summary.pct_change
    )
    exceeds = pp_diff > config.pp_tolerance

    if flipped:
        return ForkEvaluation(
            rule=rule,
            applied=True,
            summary=fork_summary,
            pp_diff=pp_diff,
            triggered_depends=True,
            reason=(
                f"Direction flipped under '{rule}': baseline {fmt_decimal(baseline.pct_change)}% "
                f"vs fork {fmt_decimal(fork_summary.pct_change)}% "
                f"(diff={fmt_decimal(pp_diff)} pp)."
            ),
        )

    if exceeds:
        return ForkEvaluation(
            rule=rule,
            applied=True,
            summary=fork_summary,
            pp_diff=pp_diff,
            triggered_depends=True,
            reason=(
                f"Change shifted by {fmt_decimal(pp_diff)} pp under '{rule}', "
                f"exceeding pp_tolerance={fmt_decimal(config.pp_tolerance)} pp."
            ),
        )

    return ForkEvaluation(
        rule=rule,
        applied=True,
        summary=fork_summary,
        pp_diff=pp_diff,
        triggered_depends=False,
        reason=(
            f"Stable under '{rule}': shifted by {fmt_decimal(pp_diff)} pp "
            f"(<= {fmt_decimal(config.pp_tolerance)} pp tolerance)."
        ),
    )


def decide_verdict(
    baseline: PeriodSummary,
    fork_evaluations: list[ForkEvaluation],
    config: VerdictConfig,
) -> VerdictDecision:
    """Produce the overall Holds / Depends / Not enough data verdict."""
    if baseline.before_rows < config.min_rows or baseline.after_rows < config.min_rows:
        return VerdictDecision(
            verdict=Verdict.NOT_ENOUGH_DATA,
            reason=(
                f"Insufficient baseline rows: before={baseline.before_rows}, "
                f"after={baseline.after_rows}, required min_rows={config.min_rows}."
            ),
        )

    if baseline.pct_change is None:
        if baseline.after_value is None:
            reason = (
                "Baseline after-period metric is undefined (empty or zero denominator); "
                "percentage change cannot be computed."
            )
        else:
            reason = (
                "Baseline before-period total is zero or empty; percentage change is undefined."
            )
        return VerdictDecision(verdict=Verdict.NOT_ENOUGH_DATA, reason=reason)

    triggered = [fe for fe in fork_evaluations if fe.applied and fe.triggered_depends]
    if triggered:
        reasons = "; ".join(fe.reason for fe in triggered)
        return VerdictDecision(verdict=Verdict.DEPENDS, reason=reasons)

    applied_forks = [fe for fe in fork_evaluations if fe.applied]
    applied_count = len(applied_forks)
    if applied_count == 0:
        if abs(baseline.pct_change) < config.min_meaningful_change_pp:
            return VerdictDecision(
                verdict=Verdict.HOLDS,
                reason=(
                    f"Holds (no meaningful change: {fmt_decimal(baseline.pct_change)}% "
                    f"is within +/-{fmt_decimal(config.min_meaningful_change_pp)} pp); "
                    "no applicable fork rules were triggered."
                ),
            )
        return VerdictDecision(
            verdict=Verdict.HOLDS,
            reason="Holds; no applicable fork rules were triggered on this dataset.",
        )

    if all(fe.within_deadband for fe in applied_forks):
        return VerdictDecision(
            verdict=Verdict.HOLDS,
            reason=(
                f"Holds (no meaningful change across {applied_count} applied fork rule(s) "
                f"within +/-{fmt_decimal(config.min_meaningful_change_pp)} pp deadband)."
            ),
        )

    return VerdictDecision(
        verdict=Verdict.HOLDS,
        reason=(
            f"Holds across {applied_count} applied fork rule(s) "
            f"within {fmt_decimal(config.pp_tolerance)} pp tolerance."
        ),
    )
