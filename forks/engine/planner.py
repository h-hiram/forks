from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional, Protocol

from pydantic import BaseModel, ConfigDict, ValidationError

from forks.engine.definitions import DefinitionsFile
from forks.engine.forks import _run_analysis_loaded
from forks.engine.loader import load_csv
from forks.engine.pii import PiiFinding, SanitizedSchema, scan_pii_and_sanitize
from forks.engine.plan import AnalysisPlan
from forks.engine.receipt import Receipt
from forks.engine.verdict import VerdictConfig, fmt_decimal

_MAX_LLM_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MiB safety cap


class PlannerError(ValueError):
    """Raised when the LLM planner fails to produce a valid AnalysisPlan."""


class LLMClient(Protocol):
    def complete(self, *, system_prompt: str, user_prompt: str) -> str: ...


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirects are disabled for LLM requests (status {code})",
            headers,
            fp,
        )


class OpenAICompatibleClient:
    """Minimal stdlib HTTP client for any OpenAI-compatible chat completions endpoint
    (OpenAI, Groq, Together, local Ollama, etc.) with zero extra SDK dependencies.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout_seconds: float = 30.0,
    ) -> None:
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("base_url must be an http:// or https:// URL.")
        self._endpoint = base_url.rstrip("/") + "/chat/completions"
        self._model = model
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._opener = urllib.request.build_opener(_NoRedirectHandler)

    def complete(self, *, system_prompt: str, user_prompt: str) -> str:
        payload = json.dumps(
            {
                "model": self._model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        req = urllib.request.Request(  # noqa: S310
            self._endpoint, data=payload, headers=headers, method="POST"
        )
        try:
            with self._opener.open(req, timeout=self._timeout) as resp:
                raw_bytes = resp.read(_MAX_LLM_RESPONSE_BYTES + 1)
                if len(raw_bytes) > _MAX_LLM_RESPONSE_BYTES:
                    raise PlannerError("LLM response exceeded maximum allowed size.")
                body = json.loads(raw_bytes.decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            raise PlannerError(f"LLM request failed: {exc}") from exc

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise PlannerError(f"Unexpected LLM response shape: {exc}") from exc
        if not isinstance(content, str):
            raise PlannerError("LLM response content must be a string.")
        return content


class AskResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    question: str
    plan: AnalysisPlan
    receipt: Receipt
    sanitized_schema: SanitizedSchema
    pii_warnings: tuple[PiiFinding, ...]
    summary: str


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _sanitize_prompt_token(text: str) -> str:
    """Strip newlines and control characters so filenames/headers cannot inject prompt lines."""
    return re.sub(r"[\x00-\x1f\x7f]+", " ", text).strip()


def extract_plan_json(raw_response: str) -> str:
    """Extract a valid JSON object from an LLM response (checking fenced blocks first,
    then scanning with JSONDecoder.raw_decode so surrounding braces in prose don't corrupt it).
    """
    text = raw_response.strip()
    decoder = json.JSONDecoder()

    # 1. Try fenced blocks first (in case prose precedes or follows the JSON fence).
    for match in _FENCE_RE.finditer(text):
        block = match.group(1).strip()
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                return block
        except json.JSONDecodeError:
            continue

    # 2. Fall back to scanning candidate '{' positions with raw_decode.
    pos = 0
    while True:
        idx = text.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(text, idx)
            if isinstance(obj, dict):
                return text[idx:end_idx]
        except json.JSONDecodeError:
            pass
        pos = idx + 1

    raise PlannerError("LLM response did not contain a JSON object.")


def build_planner_prompts(
    *,
    question: str,
    sanitized_schema: SanitizedSchema,
    definitions: Optional[DefinitionsFile] = None,
) -> tuple[str, str]:
    """Build system and user prompts containing ONLY sanitized schema metadata and definitions."""
    safe_filename = _sanitize_prompt_token(sanitized_schema.filename)
    schema_lines: list[str] = [
        f"Dataset: {safe_filename} ({sanitized_schema.row_count} rows)",
        "Columns:",
    ]
    for col in sanitized_schema.columns:
        safe_col_name = _sanitize_prompt_token(col.name)
        details = [col.duckdb_type]
        if col.pii_flagged:
            details.append("PII_FLAGGED (values redacted)")
        if col.min_date is not None and col.max_date is not None:
            details.append(f"range={col.min_date}..{col.max_date}")
        if col.low_cardinality_values:
            details.append(f"values={list(col.low_cardinality_values)}")
        schema_lines.append(f"  - {safe_col_name}: {', '.join(details)}")

    defs_block = ""
    if definitions is not None and (definitions.metrics or definitions.locked_filters):
        defs_block = "\nSaved definitions:\n" + json.dumps(
            definitions.model_dump(mode="json"), indent=2
        )

    plan_schema = json.dumps(AnalysisPlan.model_json_schema(), indent=2)

    system_prompt = (
        "You translate an analytical question into a single strict AnalysisPlan JSON object. "
        "Return ONLY valid JSON matching the schema below — no prose, no code, no SQL. "
        "Never invent columns not listed in the schema. Mark discretionary filters "
        "(like excluding refunded/cancelled statuses) with testable: true.\n\n"
        f"AnalysisPlan JSON Schema:\n{plan_schema}"
    )
    user_prompt = (
        "\n".join(schema_lines)
        + defs_block
        + f"\n\nQuestion: {question}\n\nReturn ONLY the AnalysisPlan JSON object."
    )
    return system_prompt, user_prompt


def generate_plan(
    *,
    question: str,
    sanitized_schema: SanitizedSchema,
    llm: LLMClient,
    definitions: Optional[DefinitionsFile] = None,
) -> AnalysisPlan:
    """Ask the LLM for an AnalysisPlan JSON using only sanitized schema metadata,
    then validate strictly with Pydantic (extra='forbid').
    """
    system_prompt, user_prompt = build_planner_prompts(
        question=question,
        sanitized_schema=sanitized_schema,
        definitions=definitions,
    )
    raw = llm.complete(system_prompt=system_prompt, user_prompt=user_prompt)
    json_str = extract_plan_json(raw)
    try:
        return AnalysisPlan.model_validate_json(json_str)
    except ValidationError as exc:
        raise PlannerError(f"LLM returned an invalid AnalysisPlan: {exc}") from exc


def format_deterministic_summary(receipt: Receipt) -> str:
    """Build a concise plain-English conclusion strictly from verified Receipt numbers."""
    b = receipt.baseline
    pct = f"{fmt_decimal(b.pct_change)}%" if b.pct_change is not None else "undefined"
    lines = [
        f"Verdict: {receipt.verdict.value} ({receipt.verdict_reason})",
        f"Baseline ({receipt.plan.metric.op}): {pct} "
        f"({b.before_rows} before rows -> {b.after_rows} after rows).",
    ]
    triggered = [f for f in receipt.forks if f.applied and f.triggered_depends]
    if triggered:
        for f in triggered:
            f_pct = (
                f"{fmt_decimal(f.execution.pct_change)}%"
                if f.execution is not None and f.execution.pct_change is not None
                else "undefined"
            )
            lines.append(f"Depends on '{f.rule}': changes to {f_pct} ({f.reason}).")
    if receipt.root_cause is not None:
        if receipt.root_cause.simpsons_paradox and receipt.root_cause.simpsons_paradox_reason:
            lines.append(f"Warning: {receipt.root_cause.simpsons_paradox_reason}")
        if receipt.root_cause.top_drivers:
            top = receipt.root_cause.top_drivers[0]
            if top.delta is not None:
                contrib = (
                    f" ({fmt_decimal(top.contribution_pct)}% of total change)"
                    if top.contribution_pct is not None
                    else ""
                )
                lines.append(
                    f"Top segment driver: '{top.group}' (delta={fmt_decimal(top.delta)}{contrib})."
                )
    return "\n".join(lines)


def ask_csv(
    csv_path: Path,
    question: str,
    llm: LLMClient,
    *,
    definitions: Optional[DefinitionsFile] = None,
    config: Optional[VerdictConfig] = None,
) -> AskResult:
    """End-to-end natural-language analysis on a single loaded dataset snapshot (zero TOCTOU):
    load CSV locally -> scan PII & sanitize schema -> LLM generates strict Plan JSON ->
    deterministic engine runs & stress-tests plan on the same snapshot -> deterministic summary.
    """
    loaded = load_csv(csv_path)
    try:
        sanitized = scan_pii_and_sanitize(loaded)
        plan = generate_plan(
            question=question,
            sanitized_schema=sanitized,
            llm=llm,
            definitions=definitions,
        )
        receipt = _run_analysis_loaded(
            loaded=loaded,
            plan=plan,
            config=config,
            definitions=definitions,
        )
    finally:
        loaded.close()

    summary = format_deterministic_summary(receipt)
    return AskResult(
        question=question,
        plan=receipt.plan,
        receipt=receipt,
        sanitized_schema=sanitized,
        pii_warnings=sanitized.pii_warnings,
        summary=summary,
    )
