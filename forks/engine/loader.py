from __future__ import annotations

import hashlib
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import duckdb
from sqlglot import exp

_FLOAT_TYPE_PREFIXES = ("DOUBLE", "FLOAT", "REAL")
_NUMERIC_TYPE_PREFIXES = (
    "TINYINT",
    "SMALLINT",
    "INTEGER",
    "INT",
    "BIGINT",
    "HUGEINT",
    "UTINYINT",
    "USMALLINT",
    "UINTEGER",
    "UBIGINT",
    "DECIMAL",
    "NUMERIC",
    "DOUBLE",
    "FLOAT",
    "REAL",
)
_TEMPORAL_TYPE_PREFIXES = ("DATE", "TIMESTAMP")

# High-precision fixed-point type used for all decimal/monetary columns.
MONEY_DECIMAL_TYPE = "DECIMAL(38, 10)"

# Matches ambiguous non-ISO dates like 03/04/2026, 03/04/26, 03-04-2026 (not ISO YYYY-MM-DD).
_AMBIG_DATE_RE = re.compile(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{2}|\d{4})(?:\s.*)?$")
# Anchored to a time component so plain YYYY-MM-DD dates never false-match as -DD offsets.
_ISO_OFFSET_RE = re.compile(
    r"(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)(Z|[+-]\d{2}(?::?\d{2})?)$"
)


@dataclass(frozen=True)
class ColumnInfo:
    name: str
    duckdb_type: str
    has_ambiguous_dates: bool = False
    utc_offset_minutes: Optional[int] = None
    timezone_label: str = "UTC"

    @property
    def is_numeric(self) -> bool:
        upper = self.duckdb_type.upper()
        return upper.startswith(_NUMERIC_TYPE_PREFIXES)

    @property
    def is_temporal(self) -> bool:
        upper = self.duckdb_type.upper()
        return upper.startswith(_TEMPORAL_TYPE_PREFIXES)

    @property
    def is_timestamptz(self) -> bool:
        upper = self.duckdb_type.upper()
        return "WITH TIME ZONE" in upper or upper == "TIMESTAMPTZ"


@dataclass(frozen=True)
class DatasetSchema:
    filename: str
    sha256: str
    row_count: int
    distinct_row_count: int
    columns: dict[str, ColumnInfo]

    @property
    def has_exact_duplicates(self) -> bool:
        return self.row_count > self.distinct_row_count

    @property
    def duplicate_row_count(self) -> int:
        return self.row_count - self.distinct_row_count


@dataclass
class LoadedDataset:
    connection: duckdb.DuckDBPyConnection
    schema: DatasetSchema

    def close(self) -> None:
        self.connection.close()


def compute_file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _stage_and_hash_csv(src: Path, dst: Path) -> str:
    """Stream-copy CSV to a private temp file while computing SHA-256 in a single pass
    (eliminating TOCTOU, filename glob expansion, and duplicate full-file RAM buffering).
    """
    hasher = hashlib.sha256()
    with src.open("rb") as fin, dst.open("wb") as fout:
        for chunk in iter(lambda: fin.read(65536), b""):
            hasher.update(chunk)
            fout.write(chunk)
    return hasher.hexdigest()


def _parse_offset_minutes(offset_str: str) -> tuple[int, str]:
    if offset_str == "Z":
        return 0, "UTC"
    sign = 1 if offset_str[0] == "+" else -1
    digits = offset_str[1:].replace(":", "")
    hours = int(digits[:2])
    minutes = int(digits[2:4]) if len(digits) == 4 else 0
    normalized_label = f"{offset_str[0]}{hours:02d}:{minutes:02d}"
    return sign * (hours * 60 + minutes), normalized_label


def _inspect_temporal_columns(
    conn: duckdb.DuckDBPyConnection,
    staged_csv: Path,
    temporal_cols: list[str],
) -> dict[str, tuple[bool, Optional[int], str]]:
    """Inspect raw string values for temporal columns using DuckDB's own CSV parser
    (matching delimiter, BOM, quoting, and duplicate-header handling identically) to detect:
    1. Ambiguous NN/NN/YYYY or NN-NN-YYYY dates (where no row has a day > 12 to disambiguate).
    2. Uniform explicit UTC offsets (e.g. +03:00, -05, Z); mixed offset+naive falls back to UTC.
    """
    if not temporal_cols:
        return {}

    raw_rel = conn.read_csv(str(staged_csv), all_varchar=True, header=True, sample_size=-1)
    raw_rel.create_view("_raw_temporal_probe", replace=True)
    try:
        select_expr = exp.select(
            *(exp.column(c, quoted=True) for c in temporal_cols)
        ).from_(exp.Table(this=exp.to_identifier("_raw_temporal_probe", quoted=True)))
        rows = conn.execute(select_expr.sql(dialect="duckdb")).fetchall()
    finally:
        conn.execute('DROP VIEW IF EXISTS "_raw_temporal_probe"')

    ambig_seen = [False] * len(temporal_cols)
    ambig_disambiguated = [False] * len(temporal_cols)
    offsets_seen: list[set[tuple[int, str]]] = [set() for _ in temporal_cols]
    naive_seen = [False] * len(temporal_cols)

    for row in rows:
        for idx, raw_val in enumerate(row):
            if raw_val is None:
                continue
            val = str(raw_val).strip()
            if not val:
                continue

            m_ambig = _AMBIG_DATE_RE.match(val)
            if m_ambig:
                ambig_seen[idx] = True
                p1, p2 = int(m_ambig.group(1)), int(m_ambig.group(2))
                if p1 > 12 or p2 > 12:
                    ambig_disambiguated[idx] = True

            m_off = _ISO_OFFSET_RE.search(val)
            if m_off:
                offsets_seen[idx].add(_parse_offset_minutes(m_off.group(1)))
            else:
                naive_seen[idx] = True

    results: dict[str, tuple[bool, Optional[int], str]] = {}
    for idx, col in enumerate(temporal_cols):
        ambiguous = ambig_seen[idx] and not ambig_disambiguated[idx]
        offs = offsets_seen[idx]
        if len(offs) == 1 and not naive_seen[idx]:
            minutes, label = next(iter(offs))
            results[col] = (ambiguous, minutes, label)
        elif len(offs) >= 1:
            results[col] = (ambiguous, 0, "UTC (mixed offsets normalized)")
        else:
            results[col] = (ambiguous, None, "UTC")
    return results


def _harden_before_load(conn: duckdb.DuckDBPyConnection) -> None:
    """Pin deterministic UTC timezone, single-threaded execution, and disable extension loading."""
    conn.execute("SET TimeZone = 'UTC'")
    conn.execute("SET threads = 1")
    conn.execute("SET autoinstall_known_extensions = false")
    conn.execute("SET autoload_known_extensions = false")
    conn.execute("SET allow_community_extensions = false")
    conn.execute("SET allow_unsigned_extensions = false")


def _lock_after_load(conn: duckdb.DuckDBPyConnection) -> None:
    """Disable external access and lock configuration (defense-in-depth; run in container too)."""
    conn.execute("SET enable_external_access = false")
    conn.execute("SET lock_configuration = true")


def load_csv(csv_path: Path) -> LoadedDataset:
    """Stream-stage CSV once (eliminating TOCTOU and DuckDB filename glob expansion),
    compute SHA-256, load into an isolated in-memory DuckDB instance with DECIMAL promotion
    for floating-point money columns, lock down DuckDB, and profile the schema.
    """
    resolved = csv_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"CSV file not found: {resolved}")

    conn = duckdb.connect(database=":memory:")
    try:
        _harden_before_load(conn)

        with tempfile.TemporaryDirectory(prefix="forks_") as tmp_dir:
            staged_csv = Path(tmp_dir) / "input.csv"
            file_sha256 = _stage_and_hash_csv(resolved, staged_csv)

            probe_rel = conn.read_csv(str(staged_csv), sample_size=-1)
            dtype_overrides: dict[str, str] = {}
            temporal_cols: list[str] = []
            for col_name, col_type in zip(probe_rel.columns, probe_rel.types):
                type_str = str(col_type).upper()
                if type_str.startswith(_FLOAT_TYPE_PREFIXES):
                    dtype_overrides[col_name] = MONEY_DECIMAL_TYPE
                if type_str.startswith(_TEMPORAL_TYPE_PREFIXES):
                    temporal_cols.append(col_name)

            if dtype_overrides:
                data_rel = conn.read_csv(
                    str(staged_csv),
                    dtype=dtype_overrides,
                    sample_size=-1,
                )
            else:
                data_rel = probe_rel
            data_rel.create("data")

            temporal_meta = _inspect_temporal_columns(conn, staged_csv, temporal_cols)

        _lock_after_load(conn)

        describe_rows = conn.execute('DESCRIBE "data"').fetchall()
        columns: dict[str, ColumnInfo] = {}
        for row in describe_rows:
            name, dtype = str(row[0]), str(row[1])
            if name in temporal_meta:
                ambiguous, off_min, tz_label = temporal_meta[name]
                columns[name] = ColumnInfo(
                    name=name,
                    duckdb_type=dtype,
                    has_ambiguous_dates=ambiguous,
                    utc_offset_minutes=off_min,
                    timezone_label=tz_label,
                )
            else:
                columns[name] = ColumnInfo(name=name, duckdb_type=dtype)

        row_count_res = conn.execute('SELECT COUNT(*) FROM "data"').fetchone()
        distinct_res = conn.execute(
            'SELECT COUNT(*) FROM (SELECT DISTINCT * FROM "data") AS "_d"'
        ).fetchone()
        row_count = int(row_count_res[0]) if row_count_res is not None else 0
        distinct_row_count = int(distinct_res[0]) if distinct_res is not None else 0

        schema = DatasetSchema(
            filename=resolved.name,
            sha256=file_sha256,
            row_count=row_count,
            distinct_row_count=distinct_row_count,
            columns=columns,
        )
        return LoadedDataset(connection=conn, schema=schema)
    except Exception:
        conn.close()
        raise
