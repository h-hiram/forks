# Roadmap

This document tracks what is built in Forks and what comes next, from the core Python engine to direct database connections, natural-language planning, and the web frontend.

---

## Completed

### Core Engine & CLI
- Strict Pydantic `AnalysisPlan` (`extra="forbid"`, before/after comparisons, `testable` flag on filters).
- Four metrics: `sum`, `avg`, `count`, and `ratio`.
- Five deterministic fork rules (one-at-a-time from baseline): `duplicates`, `filter:<column>`, `blank_groups`, `count_unit`, and `ratio_method`.
- Exact `Decimal` precision for money (`DECIMAL(38, 10)` promotion on load + pinned local `Decimal` context).
- Configurable verdicts (`Holds`, `Depends`, `Not enough data`) with percentage-point tolerance and a `±0.5 pp` deadband for no meaningful change.
- Date and timezone guardrails: rejects ambiguous non-ISO dates (`03/04/2026`) and preserves uniform explicit UTC offsets (`+03:00`, `-05:00`) across month boundaries.
- Replayable `.forks.json` receipts with dataset SHA-256, compiled SQL, bound parameters, thresholds, analytical choices, and runtime versions.
- CLI (`forks run` and `forks replay`).

---

## Milestone 3 — Security Suite, Saved Definitions & Root-Cause Analysis

- **Adversarial security test suite (`tests/test_attacks.py`):**
  - Malicious column names (`SQLi` payloads, quotes, semicolons).
  - Prompt-injection strings inside CSV cells.
  - CSV formula injection (`=CMD|...`, `+`, `-`, `@`).
  - DuckDB lockdown escape attempts (`read_csv_auto`, `SET enable_external_access = true`, extension loading).
- **Saved definitions (`definitions.yaml`):**
  - Store reusable metric definitions and locked filters (for example, what counts as an active customer or excluded order status) so users don't repeat them on every run.
  - Record any active definition overrides inside the receipt.
- **Root-cause segment analysis:**
  - Rank which `group_by` segments drove the overall change.
  - Detect **Simpson's paradox** (when the overall trend and every individual segment move in opposite directions).

---

## Milestone 4 — Direct Read-Only Database Connections & Multi-Table Joins

- **`DataSource` abstraction (`forks/engine/sources.py`):**
  - Keep CSV files working with zero setup.
  - Add direct **read-only** connections to **PostgreSQL**, **SQLite**, **MySQL**, and existing **DuckDB** databases (enforcing read-only connections/transactions so Forks can never `INSERT`, `UPDATE`, `DELETE`, or `DROP`).
  - Schema browser to inspect available tables and columns without pulling raw rows into memory unnecessarily.
  - Receipts for live database tables record connection target (sanitized, never credentials), table name, query timestamp, and result snapshot hash so audits remain clear even when live tables update over time.
- **Multi-table joins + Join Fan-Out Detector:**
  - Allow joining a fact table to dimension tables in `AnalysisPlan`.
  - Automatically compare row counts before and after every join and flag silent many-to-many row duplication as a critical fork.

---

## Milestone 5 — Natural-Language Plan Adapter & PII Guard

- **PII scanner (runs locally before any LLM call):**
  - Flags columns that look like emails, phone numbers, national IDs, or free-text personal data and redacts/excludes them from prompts.
- **Schema-only LLM adapter:**
  - Sends only sanitized schema metadata (column names, types, low-cardinality category values, and saved `definitions.yaml`) — never raw rows.
  - Outputs a strict `AnalysisPlan` JSON validated by Pydantic before touching the database.
  - Generates a short plain-English summary built strictly from the verified baseline, fork verdicts, and group breakdown.

---

## Milestone 6 — FastAPI Backend, Containerization & MCP Server

- **FastAPI service (`forks/api/`):**
  - Endpoints for uploading CSVs, managing read-only DB connections, running plans/questions, locking definitions, and verifying receipts.
  - Read-only DuckDB cache (`cache/<sha256>.duckdb`) for large CSVs across follow-up questions, plus a small SQLite metadata store for saved receipts and `definitions.yaml`.
- **Containerized deployment (`Dockerfile`):**
  - Run DuckDB inside a locked-down container (matching DuckDB's own security guidance).
- **MCP server mode:**
  - Expose Forks as a Model Context Protocol server so coding/AI assistants can call Forks as a verified analytical backend.

---

## Milestone 7 — Web Frontend (`web/`)

A focused, single-screen React + TypeScript interface built around showing *why* an answer holds or breaks — not a generic chat box:

1. **Data Source Bar (top):**
   - Switch between **Upload CSV** and **Connect Database (Read-Only)** (Postgres / SQLite / DuckDB).
   - Shows detected schema, row count, PII warnings, and active `definitions.yaml` rules.
2. **Question & Plan Inspector:**
   - Ask a question in plain English (or edit the structured Plan JSON directly).
   - Collapsible **Plan JSON** and **Compiled SQL** drawer so analysts can verify exactly what will run.
3. **Verdict Table & Sensitivity Strip (main panel):**
   - Clear badge (`Holds` / `Depends` / `Not enough data`) alongside the baseline change.
   - Compact **Sensitivity Strip** (visual range bar) showing how each applied fork shifts the percentage change relative to `pp_tolerance`.
   - One-click **"Lock this choice"** button next to any fork to save it straight into `definitions.yaml`.
4. **Segment Breakdown & Receipt Panel:**
   - Per-group driver table (highlighting Simpson's paradox if triggered).
   - One-click **Download `.forks.json` Receipt** and **Verify / Replay Receipt** uploader.
