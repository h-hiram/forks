from __future__ import annotations

import os
import tempfile
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forks.engine.plan import AnalysisPlan, FilterSpec, MetricSpec


class DefinitionsError(ValueError):
    """Raised when a definitions.yaml file cannot be safely loaded or validated."""


class MetricDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: MetricSpec
    default_filters: tuple[FilterSpec, ...] = Field(default_factory=tuple)
    description: str = ""


class DefinitionsFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = "1.0"
    metrics: dict[str, MetricDefinition] = Field(default_factory=dict)
    locked_filters: tuple[FilterSpec, ...] = Field(default_factory=tuple)


def load_definitions(path: Path) -> DefinitionsFile:
    """Safely load and validate a definitions.yaml file using yaml.safe_load only."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Definitions file not found: {resolved}")

    raw_text = resolved.read_text(encoding="utf-8")
    try:
        parsed = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise DefinitionsError(f"Invalid YAML in {resolved.name}: {exc}") from exc

    if parsed is None:
        return DefinitionsFile()
    if not isinstance(parsed, dict):
        raise DefinitionsError(
            f"Expected a YAML mapping at top level of {resolved.name}, got {type(parsed).__name__}"
        )

    try:
        return DefinitionsFile.model_validate(parsed)
    except ValidationError as exc:
        raise DefinitionsError(f"Invalid definitions schema in {resolved.name}: {exc}") from exc


def save_definitions(defs: DefinitionsFile, path: Path) -> None:
    """Atomically write a DefinitionsFile to YAML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = defs.model_dump(mode="json")
    payload = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)

    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".forks_defs_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _filters_equivalent(a: FilterSpec, b: FilterSpec) -> bool:
    if a.column != b.column or a.op != b.op:
        return False
    if a.op in ("in", "not_in"):
        return frozenset(a.values) == frozenset(b.values)
    return a.values == b.values


def lock_filter_definition(defs: DefinitionsFile, flt: FilterSpec) -> DefinitionsFile:
    """Return a new DefinitionsFile with `flt` locked (testable=False) without duplicates."""
    locked = flt.model_copy(update={"testable": False})
    existing = list(defs.locked_filters)
    for item in existing:
        if _filters_equivalent(item, locked):
            return defs
    existing.append(locked)
    return defs.model_copy(update={"locked_filters": tuple(existing)})


def apply_definitions_to_plan(
    plan: AnalysisPlan, defs: DefinitionsFile
) -> tuple[AnalysisPlan, tuple[str, ...]]:
    """Merge locked_filters from definitions.yaml into an AnalysisPlan.

    Any matching filter already on the plan is upgraded to testable=False (locked).
    Returns (updated_plan, applied_definition_labels).
    """
    if not defs.locked_filters:
        return plan, ()

    filters = list(plan.filters)
    applied: list[str] = []

    for locked_raw in defs.locked_filters:
        locked = locked_raw.model_copy(update={"testable": False})
        label = f"locked_filter:{locked.column}:{locked.op}"
        matched_idx = None
        for idx, existing in enumerate(filters):
            if _filters_equivalent(existing, locked):
                matched_idx = idx
                break
        if matched_idx is not None:
            filters[matched_idx] = locked
        else:
            filters.append(locked)
        applied.append(label)

    updated = plan.model_copy(update={"filters": tuple(filters)})
    return updated, tuple(applied)
