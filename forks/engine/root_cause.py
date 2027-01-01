from __future__ import annotations

import decimal
from collections.abc import Sequence
from decimal import Decimal
from typing import Optional, Protocol

from pydantic import BaseModel, ConfigDict

from forks.engine.verdict import (
    DECIMAL_PREC,
    DECIMAL_ROUNDING,
    PeriodSummary,
    VerdictConfig,
    fmt_decimal,
)


class GroupBreakdownLike(Protocol):
    @property
    def group(self) -> str: ...

    @property
    def before_rows(self) -> int: ...

    @property
    def after_rows(self) -> int: ...

    @property
    def before_value(self) -> Optional[Decimal]: ...

    @property
    def after_value(self) -> Optional[Decimal]: ...

    @property
    def pct_change(self) -> Optional[Decimal]: ...


class SegmentDriver(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    group: str
    before_rows: int
    after_rows: int
    before_value: Optional[Decimal]
    after_value: Optional[Decimal]
    delta: Optional[Decimal]
    pct_change: Optional[Decimal]
    contribution_pct: Optional[Decimal]


class RootCauseSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    top_drivers: tuple[SegmentDriver, ...]
    simpsons_paradox: bool
    simpsons_paradox_reason: Optional[str]


def analyze_root_cause(
    *,
    baseline: PeriodSummary,
    groups: Sequence[GroupBreakdownLike],
    metric_op: str,
    config: VerdictConfig,
) -> Optional[RootCauseSummary]:
    """Rank segment drivers and detect Simpson's paradox from deterministic group breakdowns.

    Returns None when there are no groups.
    """
    if not groups:
        return None

    total_delta: Optional[Decimal] = None
    if (
        metric_op == "sum"
        and baseline.before_value is not None
        and baseline.after_value is not None
    ):
        total_delta = baseline.after_value - baseline.before_value

    drivers: list[SegmentDriver] = []
    for g in groups:
        delta: Optional[Decimal] = None
        if g.before_value is not None and g.after_value is not None:
            delta = g.after_value - g.before_value

        contribution_pct: Optional[Decimal] = None
        if (
            metric_op == "sum"
            and delta is not None
            and total_delta is not None
            and total_delta != Decimal("0")
        ):
            with decimal.localcontext() as ctx:
                ctx.prec = DECIMAL_PREC
                ctx.rounding = DECIMAL_ROUNDING
                contribution_pct = (delta / total_delta) * Decimal("100")

        drivers.append(
            SegmentDriver(
                group=g.group,
                before_rows=g.before_rows,
                after_rows=g.after_rows,
                before_value=g.before_value,
                after_value=g.after_value,
                delta=delta,
                pct_change=g.pct_change,
                contribution_pct=contribution_pct,
            )
        )

    # Sort deterministically by abs(delta) descending (None last), tie-breaking by group ASC.
    drivers.sort(
        key=lambda d: (
            0 if d.delta is not None else 1,
            -abs(d.delta) if d.delta is not None else Decimal("0"),
            d.group,
        )
    )

    simpsons = False
    simpsons_reason: Optional[str] = None
    baseline_sufficient = (
        baseline.before_rows >= config.min_rows
        and baseline.after_rows >= config.min_rows
        and baseline.pct_change is not None
        and abs(baseline.pct_change) >= config.min_meaningful_change_pp
    )
    if baseline_sufficient and baseline.pct_change is not None:
        comparable = [
            g
            for g in groups
            if g.before_rows > 0 and g.after_rows > 0 and g.pct_change is not None
        ]
        # Require all observed groups to be comparable (>= 2) so a new segment appearing
        # only in `after` does not produce a false "all segments decreased" claim.
        if len(comparable) == len(groups) and len(comparable) >= 2:
            overall_pos = baseline.pct_change > Decimal("0")
            if overall_pos and all(
                g.pct_change is not None and g.pct_change < Decimal("0") for g in comparable
            ):
                simpsons = True
                simpsons_reason = (
                    f"Simpson's paradox detected: overall change is "
                    f"+{fmt_decimal(baseline.pct_change)}%, but all {len(comparable)} "
                    "segments decreased individually."
                )
            elif (not overall_pos) and all(
                g.pct_change is not None and g.pct_change > Decimal("0") for g in comparable
            ):
                simpsons = True
                simpsons_reason = (
                    f"Simpson's paradox detected: overall change is "
                    f"{fmt_decimal(baseline.pct_change)}%, but all {len(comparable)} "
                    "segments increased individually."
                )

    return RootCauseSummary(
        top_drivers=tuple(drivers),
        simpsons_paradox=simpsons,
        simpsons_paradox_reason=simpsons_reason,
    )
