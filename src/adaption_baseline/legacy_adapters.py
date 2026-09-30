"""Scenario-aware adapters for the six existing non-LLM MAPUS baselines.

The adapters preserve each legacy method's worker-selection algorithm, then replace
its unconstrained paths with scenario-aware routes and re-evaluate the solution.
No source under ``src/baselines`` is modified.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from src.baselines.solver import get_baseline_solution

from .scenario_paths import (
    ScenarioAwareRoutePlanner,
    apply_worker_pool_adaptation,
    build_adaptation_scenario,
    evaluate_paths,
)

METHODS = ("RN", "TVPG", "TCPG", "MSA", "GraphDP", "TradMAPUS")


def _legacy_kwargs(
    method: str,
    worker_infos: Mapping[str, Sequence[Any]],
    *,
    msa_num_starts: int,
    msa_max_iterations: int,
) -> Dict[str, Any]:
    if method == "MSA":
        return {"num_starts": msa_num_starts, "max_iterations": msa_max_iterations}
    if method == "TradMAPUS":
        return {
            "worker_profiles": {str(worker_id): {"preferences": {}} for worker_id in worker_infos},
            "algorithm_params": {
                "selection_beta": 0.5,
                "selection_epsilon": 1e-3,
                "max_refine_iterations": 5,
                "utility_lambda": 0.0,
                "max_negotiation_rounds": 5,
                "max_pair_attempts": 10,
                "overlap_threshold": 1e-3,
                "enable_fairness_selection": True,
                "enable_negotiation": True,
            },
        }
    return {}


def _filter_hard_infeasible_workers(
    task_settings: Mapping[str, Any],
    worker_infos: Mapping[str, Sequence[Any]],
    planner: ScenarioAwareRoutePlanner,
) -> tuple[Dict[str, list], Dict[str, str]]:
    """Exclude workers that cannot meet a hard event before legacy selection."""
    empty_coverage = np.zeros(tuple(int(value) for value in task_settings["st_grid_size"]), dtype=int)
    feasible: Dict[str, list] = {}
    excluded: Dict[str, str] = {}
    for worker_id, worker_info in worker_infos.items():
        if planner.plan(worker_id, worker_info, empty_coverage) is None:
            excluded[str(worker_id)] = "no feasible route under adaptation constraints"
        else:
            feasible[str(worker_id)] = list(worker_info)
    return feasible, excluded


def run_legacy_adaptation_baseline(
    method: str,
    task_settings: Mapping[str, Any],
    worker_infos: Mapping[str, Sequence[Any]],
    instruction_type: str,
    instruction_value: Any,
    *,
    geo_attr_info: Any = None,
    priority_weight: float = 2.0,
    msa_num_starts: int = 5,
    msa_max_iterations: int = 100,
) -> Dict[str, Any]:
    """Run one existing baseline with a scenario-aware worker pool and route layer."""
    if method not in METHODS:
        raise ValueError(f"unsupported adaptation baseline {method!r}; choose from {METHODS}")
    adapted_workers, worker_adaptation = apply_worker_pool_adaptation(
        worker_infos, instruction_type, instruction_value
    )
    scenario = build_adaptation_scenario(
        instruction_type,
        instruction_value,
        geo_attr_info=geo_attr_info,
        priority_weight=priority_weight,
    )
    planner = ScenarioAwareRoutePlanner(task_settings, scenario)
    eligible_workers, excluded_workers = _filter_hard_infeasible_workers(
        task_settings, adapted_workers, planner
    )
    if not eligible_workers:
        return {
            "selected_workers": [],
            "worker_paths": {},
            "total_cost": 0.0,
            "covered_count": 0,
            "entropy": 0.0,
            "objective": 0.0,
            "priority_covered_count": 0,
            "priority_cell_count": len(scenario.priority_cells),
            "scenario_weighted_utility": 0.0,
            "adaptation_metadata": {
                "method": method,
                "worker_adaptation": worker_adaptation,
                "eligible_worker_count": 0,
                "excluded_workers": excluded_workers,
                "route_replan_failures": {},
                "legacy_selected_workers": [],
                "scenario": scenario_to_dict(scenario),
            },
        }

    legacy_solution = get_baseline_solution(
        dict(task_settings),
        eligible_workers,
        method=method,
        **_legacy_kwargs(
            method,
            eligible_workers,
            msa_num_starts=msa_num_starts,
            msa_max_iterations=msa_max_iterations,
        ),
    )
    if not legacy_solution:
        raise RuntimeError(f"{method} returned no legacy solution")

    legacy_selected = [str(worker_id) for worker_id in legacy_solution.get("selected_workers", [])]
    coverage = np.zeros(tuple(int(value) for value in task_settings["st_grid_size"]), dtype=int)
    worker_paths: Dict[str, list] = {}
    route_replan_failures: Dict[str, str] = {}
    for worker_id in legacy_selected:
        worker_info = eligible_workers.get(worker_id)
        if worker_info is None:
            route_replan_failures[worker_id] = "not available after adaptation"
            continue
        path = planner.plan(worker_id, worker_info, coverage)
        if path is None:
            route_replan_failures[worker_id] = "no feasible scenario-aware route"
            continue
        worker_paths[worker_id] = path
        for x, y, timestamp in path:
            coverage[x, y, timestamp] = 1

    metrics = evaluate_paths(worker_paths, eligible_workers, task_settings, scenario)
    return {
        "selected_workers": list(worker_paths),
        "worker_paths": {worker_id: [list(point) for point in path] for worker_id, path in worker_paths.items()},
        **metrics,
        "adaptation_metadata": {
            "method": method,
            "worker_adaptation": worker_adaptation,
            "eligible_worker_count": len(eligible_workers),
            "excluded_workers": excluded_workers,
            "route_replan_failures": route_replan_failures,
            "legacy_selected_workers": legacy_selected,
            "legacy_metrics": {
                key: legacy_solution.get(key)
                for key in ("total_cost", "covered_count", "entropy", "objective")
            },
            "scenario": scenario_to_dict(scenario),
        },
    }


def scenario_to_dict(scenario) -> Dict[str, Any]:
    return {
        "instruction_type": scenario.instruction_type,
        "instruction_value": scenario.instruction_value,
        "blocked_area": sorted(scenario.blocked_area),
        "visited_area_per_worker": scenario.visited_area_per_worker,
        "priority_label": scenario.priority_label,
        "priority_cells": sorted(scenario.priority_cells),
        "priority_weight": scenario.priority_weight,
        **scenario.metadata,
    }
