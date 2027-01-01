# Forks

An analytical query engine that doesn't just give you a number — it shows you which hidden choices that number depends on.

## Why this exists

Most AI data-analyst tools take a question, generate SQL or Python, and hand back a clean number. The catch is that a query can run without errors, look completely reasonable, and still depend heavily on silent choices:

- Were exact duplicate rows kept or removed?
- Did excluding refunded or cancelled orders flip the trend?
- Were blank categories grouped as `"Unknown"` or dropped?
- Did `"average order value"` average across line items or across unique orders?
- Was a ratio computed as `sum(a) / sum(b)` or as the average of each row's `a / b`?

Forks separates the problem into two parts: a strict, validated query plan (JSON) and a deterministic engine that compiles that plan into DuckDB SQL, runs the baseline, flips each applicable choice one at a time on your actual data, and tells you whether the finding **Holds**, **Depends**, or has **Not enough data**.

Every run produces a verifiable `.forks.json` receipt with the dataset SHA-256 hash, compiled SQL, parameters, thresholds, analytical choices, and runtime versions so someone else can replay it bit-for-bit.

## What works today

- **Four metrics (before/after comparisons):** `sum`, `avg`, `count`, and `ratio`.
- **Five deterministic fork rules (one-at-a-time from baseline):**
  - `duplicates` — keep vs. remove exact duplicate rows in the analyzed slice.
  - `filter:<column>` — toggles any filter marked `testable: true`.
  - `blank_groups` — keep blank/NULL `group_by` values as `"Unknown"` vs. drop them.
  - `count_unit` — rows vs. unique `id_column` for `count` and `avg`.
  - `ratio_method` — ratio of totals vs. average of per-row ratios.
- **Exact decimal math for money:** floating-point CSV columns are promoted to `DECIMAL(38, 10)` on load, and percentage changes use a pinned local `Decimal` context (`prec=28`, `ROUND_HALF_EVEN`).
- **Verdict rules (all configurable):**
  - `Not enough data` — either period has fewer non-null metric rows than `min_rows` (default `30`), or the baseline percentage change is undefined.
  - `Depends` — an applied fork flips the direction (outside the `±0.5 pp` deadband), shifts the change by more than `pp_tolerance` percentage points (default `2.0 pp`), or drops a period below `min_rows`.
  - `Holds` — the direction stays consistent and every applied fork stays within `pp_tolerance` (or both baseline and fork are within the deadband, reported as no meaningful change).
- **Date & timezone guardrails:** rejects ambiguous non-ISO dates like `03/04/2026` instead of letting DuckDB guess `MM/DD` vs `DD/MM`, and preserves uniform explicit UTC offsets (such as `+03:00`) across month boundaries.
- **Saved definitions (`definitions.yaml`):** lock filters (`testable: false`) once and apply them across runs via `yaml.safe_load`; receipts record `applied_definitions` and verify them on replay.
- **Root-cause breakdown & Simpson's paradox detection:** ranks segment drivers by impact (`delta` and `contribution_pct`) and flags when the overall change and every segment point in opposite directions.
- **Local PII scanner & schema-only LLM planner:** scans column names (including `camelCase`) and cell values for emails, phones, SSNs, Luhn-valid credit cards, IPv4s, and DOBs locally before sending *only* sanitized schema metadata to any OpenAI-compatible LLM (`ask_csv`) — never raw rows, never PII values.
- **Adversarial security test suite:** `tests/test_attacks.py` verifies SQLi headers/values, prompt-injected cells, CSV formulas, DuckDB lockdown escapes, YAML RCE payloads, and SSRF protection.
- **Replayable receipts & CLI:** `forks run` (with optional `--definitions`), `forks replay`, and `forks scan-pii`.

## Security model (and its limits)

Forks never executes LLM-generated Python. Plans are validated with strict Pydantic schemas (`extra="forbid"`), validated against the actual CSV schema, and compiled to DuckDB SQL through `sqlglot` ASTs with quoted identifiers and bound `?` parameters.

When loading a CSV, Forks streams it into a private temp file while hashing it (avoiding TOCTOU races and DuckDB filename glob expansion), pins `TimeZone = 'UTC'` and `threads = 1`, disables extension autoloading/autoinstalling, and sets `enable_external_access = false` and `lock_configuration = true` after table creation.

DuckDB documents that these settings alone are not a complete sandbox, so for untrusted files in production you should still run Forks inside a container.

## Quick start

Requires Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run an analysis from the CLI using a plan JSON file:

```bash
python -m forks.cli run tests/fixtures/user_sample.csv \
  --plan plan.json \
  --min-rows 2 \
  --out receipt.forks.json
```

Replay and verify a saved receipt against the original CSV:

```bash
python -m forks.cli replay receipt.forks.json tests/fixtures/user_sample.csv
```

Run the test suite and checks:

```bash
pytest -v
ruff check forks tests
mypy forks tests
```

## Trade-offs

A fixed plan schema handles fewer ad-hoc questions than free-form Python scripts. That's deliberate: constraining the plan is what makes deterministic sensitivity testing, replayable receipts, and zero-`exec()` security possible.

## Roadmap

See [ROADMAP.md](ROADMAP.md) for the full plan covering the adversarial security suite, `definitions.yaml`, direct read-only database connections (Postgres, SQLite, MySQL, DuckDB), natural-language planning with PII warnings, FastAPI/Docker, and the React web frontend.

## License

Apache 2.0 — see [LICENSE](LICENSE).
