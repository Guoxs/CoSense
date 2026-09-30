"""Scenario-aware adapters for MAPUS baselines."""

from .legacy_adapters import METHODS, run_legacy_adaptation_baseline
from .single_llm_adapter import run_single_llm_adaptation_baseline

ALL_METHODS = (*METHODS, "SingleLLM")

__all__ = [
    "METHODS",
    "ALL_METHODS",
    "run_legacy_adaptation_baseline",
    "run_single_llm_adaptation_baseline",
]
