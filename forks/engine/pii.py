from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field
from sqlglot import exp

from forks.engine.compile import _date_expr
from forks.engine.loader import LoadedDataset

_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")

_PII_NAME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email", re.compile(r"(^|[_\-\s])e?mail([_\-\s]|$)", re.IGNORECASE)),
    (
        "phone",
        re.compile(r"(^|[_\-\s])(phone|mobile|cell|tel|telephone)([_\-\s]|$)", re.IGNORECASE),
    ),
    (
        "ssn",
        re.compile(r"(^|[_\-\s])(ssn|social[_\-\s]?security)([_\-\s]|$)", re.IGNORECASE),
    ),
    (
        "national_id",
        re.compile(
            r"(^|[_\-\s])(national[_\-\s]?id|passport|driver[_\-\s]?licen[sc]e)([_\-\s]|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "credit_card",
        re.compile(
            r"(^|[_\-\s])(credit[_\-\s]?card|card[_\-\s]?num(ber)?|iban|pan)([_\-\s]|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "personal_name",
        re.compile(
            r"(^|[_\-\s])(first[_\-\s]?name|last[_\-\s]?name|full[_\-\s]?name)([_\-\s]|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "address",
        re.compile(
            r"(^|[_\-\s])(street|home[_\-\s]?address|mailing[_\-\s]?address|billing[_\-\s]?address)([_\-\s]|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "dob",
        re.compile(
            r"(^|[_\-\s])(dob|date[_\-\s]?of[_\-\s]?birth|birth[_\-\s]?date)([_\-\s]|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "ip_address",
        re.compile(r"(^|[_\-\s])ip[_\-\s]?addr(ess)?([_\-\s]|$)", re.IGNORECASE),
    ),
)

# Unanchored search patterns so embedded PII (e.g. "Contact: alice@acme.com") is also caught.
_EMAIL_VAL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_VAL_RE = re.compile(
    r"(?<![\d-])(?:\+?\d{1,3}[\s.-])?(?:\(\d{2,4}\)|\d{2,4})[\s.-]\d{3,4}[\s.-]\d{3,4}(?![\d-])"
)
_SSN_VAL_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_CC_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){13,19}(?!\d)")
_IPV4_VAL_RE = re.compile(
    r"(?<!\d)(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)(?!\d)"
)

_SUSPICIOUS_PROMPT_RE = re.compile(
    r"(ignore\s+(all\s+)?previous|disregard\s+prior|system\s*:|assistant\s*:|"
    r"user\s*:|\[INST\]|###\s*instruction|```|<\|)",
    re.IGNORECASE,
)

_SAMPLE_LIMIT = 500
_MAX_ENUM_CARDINALITY = 15
_MAX_ENUM_LEN = 40


class PiiFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    column: str
    pii_types: tuple[str, ...]
    matched_by_name: bool
    matched_rows: int
    reason: str


class SanitizedColumn(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    duckdb_type: str
    pii_flagged: bool
    min_date: Optional[str] = None
    max_date: Optional[str] = None
    low_cardinality_values: tuple[str, ...] = Field(default_factory=tuple)


class SanitizedSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    filename: str
    row_count: int
    columns: tuple[SanitizedColumn, ...]
    pii_warnings: tuple[PiiFinding, ...]


def _normalize_col_name(col_name: str) -> str:
    """Split camelCase into underscore-separated tokens so e.g. customerEmail matches email."""
    return _CAMEL_BOUNDARY_RE.sub(r"\1_\2", col_name)


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _detect_value_pii_types(val: str) -> set[str]:
    found: set[str] = set()
    if _EMAIL_VAL_RE.search(val):
        found.add("email")
    if _SSN_VAL_RE.search(val):
        found.add("ssn")
    if _IPV4_VAL_RE.search(val):
        found.add("ip_address")
    for m_phone in _PHONE_VAL_RE.finditer(val):
        digit_count = sum(ch.isdigit() for ch in m_phone.group(0))
        if 7 <= digit_count <= 15:
            found.add("phone")
            break
    for m_cc in _CC_CANDIDATE_RE.finditer(val):
        digits = re.sub(r"[\s-]", "", m_cc.group(0))
        if _luhn_valid(digits):
            found.add("credit_card")
            break
    return found


def _is_safe_enum_value(val: str) -> bool:
    if not val or len(val) > _MAX_ENUM_LEN:
        return False
    if any(ord(ch) < 32 for ch in val):
        return False
    if _SUSPICIOUS_PROMPT_RE.search(val):
        return False
    if _detect_value_pii_types(val):
        return False
    return True


def scan_pii_and_sanitize(loaded: LoadedDataset) -> SanitizedSchema:
    """Scan a loaded DuckDB dataset locally for PII (by column name and sampled values)
    and return a SanitizedSchema safe to share with an LLM planner (no raw rows, no PII values).
    """
    conn = loaded.connection
    data_table = exp.Table(this=exp.to_identifier("data", quoted=True))

    sanitized_cols: list[SanitizedColumn] = []
    warnings: list[PiiFinding] = []

    for col_name, col_info in loaded.schema.columns.items():
        norm_name = _normalize_col_name(col_name)
        name_hits = [
            pii_type for pii_type, pat in _PII_NAME_PATTERNS if pat.search(norm_name)
        ]
        value_hits: set[str] = set()
        matched_rows = 0

        col_expr = exp.column(col_name, quoted=True)
        min_date: Optional[str] = None
        max_date: Optional[str] = None
        enum_values: tuple[str, ...] = ()

        if not col_info.is_temporal:
            # Sample deterministically (ordered) across string and integer columns for PII values.
            sample_q = (
                exp.select(exp.Cast(this=col_expr, to=exp.DataType.build("VARCHAR")))
                .from_(data_table)
                .where(exp.Not(this=exp.Is(this=col_expr.copy(), expression=exp.Null())))
                .order_by(exp.Literal.number(1))
                .limit(_SAMPLE_LIMIT)
            )
            sample_rows = conn.execute(sample_q.sql(dialect="duckdb")).fetchall()
            for (raw_val,) in sample_rows:
                val = str(raw_val).strip()
                if not val:
                    continue
                row_pii = _detect_value_pii_types(val)
                if row_pii:
                    matched_rows += 1
                    value_hits.update(row_pii)

        # Also inspect distinct values of low-cardinality string columns so late-row PII
        # (beyond _SAMPLE_LIMIT) still sets pii_flagged=True instead of being silently dropped.
        distinct_candidates: Optional[list[str]] = None
        if not col_info.is_numeric and not col_info.is_temporal:
            dist_q = (
                exp.select(exp.Cast(this=col_expr, to=exp.DataType.build("VARCHAR")))
                .distinct()
                .from_(data_table)
                .where(exp.Not(this=exp.Is(this=col_expr.copy(), expression=exp.Null())))
                .order_by(exp.Literal.number(1))
                .limit(_MAX_ENUM_CARDINALITY + 1)
            )
            dist_rows = conn.execute(dist_q.sql(dialect="duckdb")).fetchall()
            if len(dist_rows) <= _MAX_ENUM_CARDINALITY:
                distinct_candidates = [str(r[0]).strip() for r in dist_rows if str(r[0]).strip()]
                for cand in distinct_candidates:
                    cand_pii = _detect_value_pii_types(cand)
                    if cand_pii:
                        value_hits.update(cand_pii)
                        if matched_rows == 0:
                            matched_rows = 1

        all_pii = tuple(sorted(set(name_hits) | value_hits))
        pii_flagged = len(all_pii) > 0

        if pii_flagged:
            parts: list[str] = []
            if name_hits:
                parts.append(f"column name matches {', '.join(sorted(set(name_hits)))}")
            if matched_rows > 0:
                parts.append(
                    f"{matched_rows} sampled row(s) matched {', '.join(sorted(value_hits))}"
                )
            warnings.append(
                PiiFinding(
                    column=col_name,
                    pii_types=all_pii,
                    matched_by_name=len(name_hits) > 0,
                    matched_rows=matched_rows,
                    reason="; ".join(parts),
                )
            )
        elif col_info.is_temporal:
            # Only expose min/max dates for non-PII temporal columns (never DOB!),
            # using the same UTC-offset date expression as compile.py.
            utc_offset = col_info.utc_offset_minutes if col_info.is_timestamptz else None
            d_expr = _date_expr(col_name, utc_offset)
            bounds_q = exp.select(
                exp.Min(this=d_expr),
                exp.Max(this=d_expr.copy()),
            ).from_(data_table)
            row = conn.execute(bounds_q.sql(dialect="duckdb")).fetchone()
            if row is not None:
                if row[0] is not None:
                    min_date = str(row[0])
                if row[1] is not None:
                    max_date = str(row[1])
        elif distinct_candidates is not None and distinct_candidates:
            if all(_is_safe_enum_value(v) for v in distinct_candidates):
                enum_values = tuple(distinct_candidates)

        sanitized_cols.append(
            SanitizedColumn(
                name=col_name,
                duckdb_type=col_info.duckdb_type,
                pii_flagged=pii_flagged,
                min_date=min_date,
                max_date=max_date,
                low_cardinality_values=enum_values,
            )
        )

    return SanitizedSchema(
        filename=loaded.schema.filename,
        row_count=loaded.schema.row_count,
        columns=tuple(sanitized_cols),
        pii_warnings=tuple(warnings),
    )
