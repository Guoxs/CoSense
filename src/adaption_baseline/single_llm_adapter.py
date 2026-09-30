"""Scenario-aware wrapper for the existing SingleLLM baseline.

The wrapper reuses ``src.baselines.single_llm.SingleLLMBaseline`` unchanged. It
injects adaptation requirements into every LLM iteration and validates every path
submitted through the original ``propose_solution`` tool against hard constraints.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, Mapping, Optional, Sequence

from src.baselines.single_llm import SingleLLMBaseline

from .legacy_adapters import _filter_hard_infeasible_workers, scenario_to_dict
from .scenario_paths import (
    AdaptationScenario,
    ScenarioAwareRoutePlanner,
    apply_worker_pool_adaptation,
    build_adaptation_scenario,
    evaluate_paths,
)


class ScenarioAwareSingleLLMBaseline(SingleLLMBaseline):
    """Existing SingleLLM solver with scenario instructions and hard validation."""

    def __init__(self, *args: Any, scenario: AdaptationScenario, **kwargs: Any):
        self.adaptation_scenario = scenario
        super().__init__(*args, **kwargs)

    def _validate_path(self, worker_id: Any, path: list[list[int]]) -> bool:
        """Require both original path feasibility and adaptation hard constraints."""
        if not super()._validate_path(worker_id, path):
            return False
        cells = {(int(point[0]), int(point[1])) for point in path}
        if cells & self.adaptation_scenario.blocked_area:
            return False
        required_visits = set(
            self.adaptation_scenario.visited_area_per_worker.get(str(worker_id), [])
        )
        return required_visits.issubset(cells)

    def _build_iteration_prompt(self, iter_num: int) -> str:
        prompt = super()._build_iteration_prompt(iter_num)
        scenario = self.adaptation_scenario
        requirements: list[str] = [
            "ADAPTATION EVENT — every submitted path is automatically checked against these requirements."
        ]
        if scenario.blocked_area:
            requirements.append(
                "HARD CONSTRAINT: Do not enter blocked cells: "
                f"{sorted(scenario.blocked_area)}."
            )
        if scenario.visited_area_per_worker:
            requirements.append(
                "HARD CONSTRAINT: The following workers must visit every listed cell: "
                f"{scenario.visited_area_per_worker}."
            )
        if scenario.priority_cells:
            requirements.append(
                f"PRIORITY OBJECTIVE: Increase sensing in {scenario.priority_label or 'target'} cells "
                f"{sorted(scenario.priority_cells)}. These cells receive a weight of "
                f"{scenario.priority_weight:g}; choose feasible routes that cover them."
            )
        if scenario.instruction_type == "worker_add":
            requirements.append(
                "EVENT: Newly added workers are available. Consider them together with existing workers."
            )
        if scenario.instruction_type == "worker_remove":
            requirements.append(
                "EVENT: Unavailable workers were removed from the available-worker list. Never refer to them."
            )
        return prompt + "\n\n" + "\n".join(requirements)


def run_single_llm_adaptation_baseline(
    task_settings: Mapping[str, Any],
    worker_infos: Mapping[str, Sequence[Any]],
    instruction_type: str,
    instruction_value: Any,
    *,
    worker_profiles: Optional[Mapping[str, Dict[str, Any]]] = None,
    geo_attr_info: Any = None,
    llm_config: Mapping[str, Any],
    log_dir: Optional[str] = None,
    priority_weight: float = 2.0,
) -> Dict[str, Any]:
    """Run SingleLLM after applying the adaptation event and constraints."""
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
            "llm_usage": {},
            "adaptation_metadata": {
                "method": "SingleLLM",
                "worker_adaptation": worker_adaptation,
                "eligible_worker_count": 0,
                "excluded_workers": excluded_workers,
                "route_replan_failures": {},
                "scenario": scenario_to_dict(scenario),
            },
        }

    profiles = {
        worker_id: dict((worker_profiles or {}).get(worker_id, {}))
        for worker_id in eligible_workers
    }
    worker_tuples = [
        (worker_id, info[0], info[1], info[2], info[3], info[4])
        for worker_id, info in eligible_workers.items()
    ]
    baseline = ScenarioAwareSingleLLMBaseline(
        dict(task_settings),
        worker_tuples,
        worker_profiles=profiles,
        geo_attr_df=geo_attr_info,
        llm_config=dict(llm_config),
        log_dir=log_dir,
        scenario=scenario,
    )
    legacy_solution = asyncio.run(baseline.solve())

    worker_paths = {
        str(worker_id): [tuple(point) for point in path]
        for worker_id, path in legacy_solution.get("worker_paths", {}).items()
        if str(worker_id) in eligible_workers
    }
    metrics = evaluate_paths(worker_paths, eligible_workers, task_settings, scenario)
    return {
        "selected_workers": list(worker_paths),
        "worker_paths": {
            worker_id: [list(point) for point in path] for worker_id, path in worker_paths.items()
        },
        **metrics,
        "llm_usage": legacy_solution.get("llm_usage", {}),
        "llm_log_file": legacy_solution.get("llm_log_file"),
        "llm_summary_file": legacy_solution.get("llm_summary_file"),
        "adaptation_metadata": {
            "method": "SingleLLM",
            "worker_adaptation": worker_adaptation,
            "eligible_worker_count": len(eligible_workers),
            "excluded_workers": excluded_workers,
            "route_replan_failures": {},
            "llm_selected_workers": [str(worker_id) for worker_id in legacy_solution.get("selected_workers", [])],
            "llm_metrics_before_scenario_evaluation": {
                key: legacy_solution.get(key)
                for key in ("total_cost", "covered_count", "entropy", "objective")
            },
            "scenario": scenario_to_dict(scenario),
        },
    }
