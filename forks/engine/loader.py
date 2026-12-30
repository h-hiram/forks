from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path

import duckdb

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


@dataclass(frozen=True)
class ColumnInfo:
    name: str
    duckdb_type: str

    @property
    def is_numeric(self) -> bool:
        upper = self.duckdb_type.upper()
        return upper.startswith(_NUMERIC_TYPE_PREFIXES)

    @property
    def is_temporal(self) -> bool:
        upper = self.duckdb_type.upper()
        return upper.startswith(_TEMPORAL_TYPE_PREFIXES)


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


def _harden_before_load(conn: duckdb.DuckDBPyConnection) -> None:
    """Pin deterministic UTC timezone and disable extension autoloading before ingesting CSV."""
    conn.execute("SET TimeZone = 'UTC'")
    conn.execute("SET autoinstall_known_extensions = false")
    conn.execute("SET autoload_known_extensions = false")
    conn.execute("SET allow_community_extensions = false")
    conn.execute("SET allow_unsigned_extensions = false")


def _lock_after_load(conn: duckdb.DuckDBPyConnection) -> None:
    """Disable external access and lock configuration (defense-in-depth; run in container too)."""
    conn.execute("SET enable_external_access = false")
    conn.execute("SET lock_configuration = true")


def load_csv(csv_path: Path) -> LoadedDataset:
    """Read CSV bytes once (eliminating TOCTOU and DuckDB filename glob expansion),
    compute SHA-256, load into an isolated in-memory DuckDB instance with DECIMAL promotion
    for floating-point money columns, lock down DuckDB, and profile the schema.
    """
    resolved = csv_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"CSV file not found: {resolved}")

    # Read once into memory so SHA-256 and DuckDB ingestion see identical bytes.
    # Stage into a private temp file named `input.csv` so TOCTOU races and DuckDB
    # filename glob expansion ([], *, ?) are eliminated with zero extra dependencies.
    raw_bytes = resolved.read_bytes()
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    conn = duckdb.connect(database=":memory:")
    try:
        _harden_before_load(conn)

        with tempfile.TemporaryDirectory(prefix="forks_") as tmp_dir:
            staged_csv = Path(tmp_dir) / "input.csv"
            staged_csv.write_bytes(raw_bytes)

            # Step 1: Probe inferred types from staged snapshot.
            probe_rel = conn.read_csv(str(staged_csv), sample_size=-1)
            dtype_overrides: dict[str, str] = {}
            for col_name, col_type in zip(probe_rel.columns, probe_rel.types):
                type_str = str(col_type).upper()
                if type_str.startswith(_FLOAT_TYPE_PREFIXES):
                    dtype_overrides[col_name] = MONEY_DECIMAL_TYPE

            # Step 2: Materialize `data` with DECIMAL overrides so money values are parsed
            # directly from CSV text into exact fixed-point decimals (no IEEE-754 drift).
            if dtype_overrides:
                data_rel = conn.read_csv(
                    str(staged_csv),
                    dtype=dtype_overrides,
                    sample_size=-1,
                )
            else:
                data_rel = probe_rel
            data_rel.create("data")

        # Step 3: Lock down DuckDB immediately after table creation.
        _lock_after_load(conn)

        # Step 4: Profile schema & exact duplicate count under the locked connection.
        describe_rows = conn.execute('DESCRIBE "data"').fetchall()
        columns = {
            str(row[0]): ColumnInfo(name=str(row[0]), duckdb_type=str(row[1]))
            for row in describe_rows
        }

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
