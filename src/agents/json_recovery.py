"""Recover structured Pydantic outputs when models return markdown-wrapped JSON."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, List, Optional, TypeVar

from pydantic import BaseModel, ValidationError

from src.core.models import WorkerPath, PathReroutePlan

T = TypeVar("T", bound=BaseModel)


def extract_raw_output_from_parse_error(error_str: str) -> str:
    """Extract embedded model text from Agents SDK structured-output parse errors."""
    marker = "Invalid JSON when parsing "
    if marker not in error_str:
        return error_str
    start = error_str.index(marker) + len(marker)
    for end_marker in (" for TypeAdapter", "; 1 validation"):
        end = error_str.find(end_marker, start)
        if end > start:
            return error_str[start:end]
    return error_str[start:]


def _json_dicts_from_brace_scan(text: str) -> List[dict]:
    found: List[dict] = []
    for pos, char in enumerate(text):
        if char != "{":
            continue
        depth = 0
        for end in range(pos, len(text)):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[pos : end + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(obj, dict):
                        found.append(obj)
                    break
    return found


def iter_json_dict_candidates(text: str) -> List[dict]:
    """Collect JSON object dicts from bare JSON, fenced blocks, or brace scanning."""
    if not text or not text.strip():
        return []

    candidates: List[str] = []
    stripped = text.strip()
    if stripped.startswith("{"):
        candidates.append(stripped)
    for match in re.finditer(
        r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL | re.IGNORECASE
    ):
        block = match.group(1).strip()
        if block:
            candidates.append(block)

    objects: List[dict] = []
    seen: set[str] = set()

    def _add_obj(obj: Any) -> None:
        if not isinstance(obj, dict):
            return
        key = json.dumps(obj, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            objects.append(obj)

    for candidate in candidates:
        try:
            _add_obj(json.loads(candidate))
        except json.JSONDecodeError:
            for obj in _json_dicts_from_brace_scan(candidate):
                _add_obj(obj)

    for obj in _json_dicts_from_brace_scan(text):
        _add_obj(obj)

    return objects


def parse_model_from_text(
    text: str,
    model_cls: type[T],
    matches: Callable[[dict], bool],
) -> Optional[T]:
    """Parse the first JSON object in text that satisfies matches into model_cls."""
    for obj in iter_json_dict_candidates(text):
        if not matches(obj):
            continue
        try:
            return model_cls.model_validate(obj)
        except (ValidationError, TypeError, ValueError):
            continue
    return None


def recover_from_agent_error(
    exc: Exception,
    *,
    parse_text: Callable[[str], Optional[T]],
) -> Optional[T]:
    """Recover a model when the model returned valid JSON inside prose or fences."""
    error_str = str(exc)
    if "trailing characters" not in error_str and "Invalid JSON" not in error_str:
        return None
    raw = extract_raw_output_from_parse_error(error_str)
    return parse_text(raw)


def _matches_worker_path(obj: dict) -> bool:
    return "final_path" in obj


def _matches_path_reroute_plan(obj: dict) -> bool:
    return all(
        k in obj
        for k in (
            "first_worker_id",
            "first_rerouted_path",
            "second_worker_id",
            "second_rerouted_path",
        )
    )


def parse_worker_path_from_text(text: str) -> Optional[WorkerPath]:
    return parse_model_from_text(text, WorkerPath, _matches_worker_path)


def parse_path_reroute_plan_from_text(text: str) -> Optional[PathReroutePlan]:
    return parse_model_from_text(text, PathReroutePlan, _matches_path_reroute_plan)


def recover_worker_path_from_agent_error(exc: Exception) -> Optional[WorkerPath]:
    return recover_from_agent_error(exc, parse_text=parse_worker_path_from_text)


def recover_path_reroute_plan_from_agent_error(exc: Exception) -> Optional[PathReroutePlan]:
    return recover_from_agent_error(exc, parse_text=parse_path_reroute_plan_from_text)
