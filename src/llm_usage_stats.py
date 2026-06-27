"""
Aggregate and log token usage / API call counts from OpenAI Agents SDK ``Runner.run`` results.

See: https://openai.github.io/openai-agents-python/usage/
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, Dict, List, MutableMapping, Optional

try:
    from agents import ModelSettings
except ImportError:  # pragma: no cover
    ModelSettings = None  # type: ignore[misc, assignment]


def model_settings_with_optional_usage(
    *,
    model_name: str | None = None,
    **kwargs: Any,
) -> Any:
    """Build ``ModelSettings``, enabling ``include_usage=True`` when supported by the SDK."""
    if model_name and "qwen" in model_name.lower():
        extra_body = dict(kwargs.pop("extra_body", None) or {})
        extra_body.setdefault("enable_thinking", False)
        kwargs["extra_body"] = extra_body

    if ModelSettings is None:
        return None
    try:
        return ModelSettings(**kwargs, include_usage=True)
    except TypeError:
        return ModelSettings(**kwargs)


def _usage_from_run_result(result: Any) -> Optional[Any]:
    cw = getattr(result, "context_wrapper", None)
    if cw is None:
        return None
    return getattr(cw, "usage", None)


def usage_snapshot(usage: Any) -> Dict[str, int]:
    """Normalize usage object to plain ints."""
    if usage is None:
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "api_calls": 0}
    inp = int(getattr(usage, "input_tokens", None) or 0)
    out = int(getattr(usage, "output_tokens", None) or 0)
    tot = getattr(usage, "total_tokens", None)
    if tot is None:
        tot = inp + out
    else:
        tot = int(tot or 0)
    reqs = int(getattr(usage, "requests", None) or 0)
    return {
        "input_tokens": inp,
        "output_tokens": out,
        "total_tokens": tot,
        "api_calls": reqs,
    }


def accumulate_run_usage(totals: MutableMapping[str, int], result: Any) -> Optional[Dict[str, int]]:
    """
    Merge ``result.context_wrapper.usage`` into ``totals`` (keys: input_tokens, output_tokens,
    total_tokens, api_calls).

    Returns the snapshot merged for this single run, or ``None`` if no usage was present.
    """
    snap = usage_snapshot(_usage_from_run_result(result))
    if not (
        snap["input_tokens"] or snap["output_tokens"] or snap["total_tokens"] or snap["api_calls"]
    ):
        return None
    totals["input_tokens"] = totals.get("input_tokens", 0) + snap["input_tokens"]
    totals["output_tokens"] = totals.get("output_tokens", 0) + snap["output_tokens"]
    totals["total_tokens"] = totals.get("total_tokens", 0) + snap["total_tokens"]
    totals["api_calls"] = totals.get("api_calls", 0) + snap["api_calls"]
    return snap


def accumulate_run_usage_from_agents_exception(
    totals: MutableMapping[str, int], exc: BaseException
) -> Optional[Dict[str, int]]:
    """
    When ``Runner.run`` raises ``AgentsException`` (e.g. ``MaxTurnsExceeded``), the SDK may attach
    ``exc.run_data.context_wrapper`` with aggregated usage for the partial run.
    """
    rd = getattr(exc, "run_data", None)
    if rd is None:
        return None
    cw = getattr(rd, "context_wrapper", None)
    if cw is None:
        return None
    return accumulate_run_usage(totals, SimpleNamespace(context_wrapper=cw))


def average_usage_across_agents(agent_totals: List[MutableMapping[str, int]]) -> Dict[str, float]:
    """Mean token counts and API calls across participant (or other) agent counters."""
    n = len(agent_totals)
    if n == 0:
        return {"input_tokens": 0.0, "output_tokens": 0.0, "total_tokens": 0.0, "api_calls": 0.0}
    keys = ("input_tokens", "output_tokens", "total_tokens", "api_calls")
    return {k: sum(d.get(k, 0) for d in agent_totals) / float(n) for k in keys}


def log_llm_run_snapshot(logger: logging.Logger, tag: str, snap: Dict[str, int], level: int = logging.INFO) -> None:
    logger.log(
        level,
        "[LLM usage] %s | input_tokens=%s output_tokens=%s total_tokens=%s api_calls=%s",
        tag,
        snap["input_tokens"],
        snap["output_tokens"],
        snap["total_tokens"],
        snap["api_calls"],
    )


def log_llm_usage_totals(logger: logging.Logger, scope: str, totals: MutableMapping[str, int], level: int = logging.INFO) -> None:
    logger.log(
        level,
        "[LLM usage totals] %s | input_tokens=%s output_tokens=%s total_tokens=%s api_calls=%s",
        scope,
        totals.get("input_tokens", 0),
        totals.get("output_tokens", 0),
        totals.get("total_tokens", 0),
        totals.get("api_calls", 0),
    )


def record_run_result_usage(
    logger: logging.Logger,
    totals: MutableMapping[str, int],
    result: Any,
    tag: str,
    level: int = logging.INFO,
) -> None:
    """Accumulate usage from a successful ``Runner.run`` result and write one log line."""
    snap = accumulate_run_usage(totals, result)
    if snap is None:
        logger.debug("[LLM usage] %s | no usage data (provider may omit usage fields)", tag)
        return
    log_llm_run_snapshot(logger, tag, snap, level=level)
