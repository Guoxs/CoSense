"""Shared scenario-aware route planning helpers for legacy baseline adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import log2
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.baselines.entropy import compute_hierarchical_entropy
from src.config import (
    build_scenario_constraints,
    get_specific_data_collection_entry,
    normalize_specific_data_collection_value,
)
from src.tools import check_path_feasibility, compute_cost
from src.utils import (
    get_high_crime_area_grids,
    get_high_landuse_area_grids,
    get_low_economic_area_grids,
)

Cell = Tuple[int, int]
Path = List[Tuple[int, int, int]]


@dataclass
class AdaptationScenario:
    instruction_type: str
    instruction_value: Any
    blocked_area: set[Cell] = field(default_factory=set)
    visited_area_per_worker: Dict[str, List[Cell]] = field(default_factory=dict)
    priority_cells: set[Cell] = field(default_factory=set)
    priority_label: str = ""
    priority_weight: float = 2.0
    metadata: Dict[str, Any] = field(default_factory=dict)


def _as_cell_pairs(value: Any) -> List[Cell]:
    cells: List[Cell] = []
    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                cells.append((int(item[0]), int(item[1])))
    return cells


def apply_worker_pool_adaptation(
    worker_infos: Mapping[str, Sequence[Any]], instruction_type: str, instruction_value: Any
) -> Tuple[Dict[str, list], Dict[str, Any]]:
    """Apply add/remove events before one of the legacy baselines is run."""
    workers = {str(worker_id): list(info) for worker_id, info in worker_infos.items()}
    metadata: Dict[str, Any] = {
        "original_worker_count": len(workers),
        "added_worker_ids": [],
        "removed_worker_ids": [],
    }
    if instruction_type == "worker_add":
        entries = instruction_value.get("workers", []) if isinstance(instruction_value, dict) else []
        if not isinstance(entries, list) or not entries:
            raise ValueError("worker_add requires {'workers': [{worker_id, worker_info}, ...]}")
        for entry in entries:
            worker_id = str(entry.get("worker_id", "")).strip() if isinstance(entry, dict) else ""
            worker_info = entry.get("worker_info") if isinstance(entry, dict) else None
            if not worker_id or worker_id in workers or not isinstance(worker_info, (list, tuple)) or len(worker_info) != 5:
                raise ValueError(f"invalid worker_add entry for {worker_id!r}")
            workers[worker_id] = list(worker_info)
            metadata["added_worker_ids"].append(worker_id)
    elif instruction_type == "worker_remove":
        worker_ids = instruction_value.get("worker_ids", []) if isinstance(instruction_value, dict) else []
        if not isinstance(worker_ids, list) or not worker_ids:
            raise ValueError("worker_remove requires {'worker_ids': [...]} ")
        normalized_ids = list(dict.fromkeys(str(worker_id) for worker_id in worker_ids))
        missing = [worker_id for worker_id in normalized_ids if worker_id not in workers]
        if missing:
            raise ValueError(f"worker_remove IDs are absent from this problem: {missing}")
        for worker_id in normalized_ids:
            workers.pop(worker_id)
        metadata["removed_worker_ids"] = normalized_ids
    metadata["adapted_worker_count"] = len(workers)
    if not workers:
        raise ValueError("worker adaptation leaves no available workers")
    return workers, metadata


def _attribute_priority_cells(geo_attr_info: Any, instruction_value: Any) -> Tuple[set[Cell], str, Dict[str, Any]]:
    entry = get_specific_data_collection_entry(normalize_specific_data_collection_value(instruction_value))
    target_type = str(entry.get("type", "high-crime")).strip().lower()
    target_value = entry.get("value")
    if target_type == "high-crime":
        cells, metadata = get_high_crime_area_grids(geo_attr_info, threshold=float(target_value))
    elif target_type == "low-economic":
        cells, metadata = get_low_economic_area_grids(geo_attr_info, threshold=float(target_value))
    else:
        cells, metadata = get_high_landuse_area_grids(geo_attr_info, str(target_value or target_type))
    return {(int(x), int(y)) for x, y, _ in cells}, target_type, metadata


def build_adaptation_scenario(
    instruction_type: str,
    instruction_value: Any,
    *,
    geo_attr_info: Any = None,
    priority_weight: float = 2.0,
) -> AdaptationScenario:
    constraints = build_scenario_constraints(instruction_type, instruction_value)
    scenario = AdaptationScenario(
        instruction_type=instruction_type,
        instruction_value=instruction_value,
        blocked_area={tuple(cell) for cell in constraints.get("blocked_area", [])},
        visited_area_per_worker={
            str(worker_id): [tuple(cell) for cell in cells]
            for worker_id, cells in constraints.get("visited_area_per_worker", {}).items()
        },
        priority_weight=float(priority_weight),
    )
    if instruction_type == "priority_area":
        scenario.priority_cells = set(_as_cell_pairs(instruction_value))
        scenario.priority_label = "priority_area"
    elif instruction_type == "specific_data_collection":
        cells, label, metadata = _attribute_priority_cells(geo_attr_info, instruction_value)
        scenario.priority_cells = cells
        scenario.priority_label = label
        scenario.metadata["priority_source"] = metadata
    return scenario


def granularity_parameters(grid_size: Sequence[int]) -> List[Tuple[int, int, int]]:
    dimensions = [int(value) for value in grid_size]
    if any(value <= 0 or value & (value - 1) for value in dimensions):
        raise ValueError(f"baseline requires power-of-two grid dimensions, got {grid_size}")
    return [(2**level, 2**level, 2**level) for level in range(1, min(int(log2(v)) for v in dimensions) + 1)]


class ScenarioAwareRoutePlanner:
    """Time-expanded path planner used after a legacy baseline selects workers."""

    def __init__(self, task_settings: Mapping[str, Any], scenario: AdaptationScenario):
        self.grid_size = tuple(int(value) for value in task_settings["st_grid_size"])
        self.scenario = scenario

    def _in_grid(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.grid_size[0] and 0 <= cell[1] < self.grid_size[1]

    @staticmethod
    def _advance_mask(mask: int, cell: Cell, visits: Sequence[Cell]) -> int:
        for index, visit_cell in enumerate(visits):
            if cell == visit_cell:
                mask |= 1 << index
        return mask

    def plan(self, worker_id: str, worker_info: Sequence[Any], coverage: np.ndarray) -> Optional[Path]:
        """Return a feasible route maximizing uncovered and priority-cell visits."""
        origin, destination, departure, arrival, _speed = worker_info
        origin_cell = (int(origin[0]), int(origin[1]))
        destination_cell = (int(destination[0]), int(destination[1]))
        departure, arrival = int(departure), int(arrival)
        visits = list(dict.fromkeys(self.scenario.visited_area_per_worker.get(str(worker_id), [])))
        if len(visits) > 12:
            raise ValueError("at most 12 required visit cells per worker are supported")
        if (
            not self._in_grid(origin_cell)
            or not self._in_grid(destination_cell)
            or origin_cell in self.scenario.blocked_area
            or destination_cell in self.scenario.blocked_area
            or any(not self._in_grid(cell) or cell in self.scenario.blocked_area for cell in visits)
            or departure < 0
            or arrival >= self.grid_size[2]
            or departure >= arrival
        ):
            return None

        full_mask = (1 << len(visits)) - 1
        initial_mask = self._advance_mask(0, origin_cell, visits)
        states: Dict[Tuple[int, int, int], float] = {(origin_cell[0], origin_cell[1], initial_mask): 0.0}
        parents: List[Dict[Tuple[int, int, int], Tuple[int, int, int]]] = []
        moves = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
        for timestamp in range(departure + 1, arrival + 1):
            next_states: Dict[Tuple[int, int, int], float] = {}
            parent: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
            remaining_steps = arrival - timestamp
            for (x, y, mask), prior_score in states.items():
                for delta_x, delta_y in moves:
                    cell = (x + delta_x, y + delta_y)
                    if not self._in_grid(cell) or cell in self.scenario.blocked_area:
                        continue
                    if abs(cell[0] - destination_cell[0]) + abs(cell[1] - destination_cell[1]) > remaining_steps:
                        continue
                    next_mask = self._advance_mask(mask, cell, visits)
                    key = (cell[0], cell[1], next_mask)
                    score = prior_score
                    if coverage[cell[0], cell[1], timestamp] == 0:
                        score += 1.0 + (self.scenario.priority_weight if cell in self.scenario.priority_cells else 0.0)
                    if score > next_states.get(key, float("-inf")):
                        next_states[key] = score
                        parent[key] = (x, y, mask)
            if not next_states:
                return None
            states, parents = next_states, [*parents, parent]

        final_key = (destination_cell[0], destination_cell[1], full_mask)
        if final_key not in states:
            return None
        path: Path = [(destination_cell[0], destination_cell[1], arrival)]
        current = final_key
        for offset in range(len(parents) - 1, -1, -1):
            previous = parents[offset][current]
            path.append((previous[0], previous[1], departure + offset))
            current = previous
        path.reverse()
        return path


def evaluate_paths(
    worker_paths: Mapping[str, Path],
    worker_infos: Mapping[str, Sequence[Any]],
    task_settings: Mapping[str, Any],
    scenario: AdaptationScenario,
) -> Dict[str, Any]:
    grid_size = tuple(int(value) for value in task_settings["st_grid_size"])
    coverage = np.zeros(grid_size, dtype=int)
    for worker_id, path in worker_paths.items():
        check = check_path_feasibility(
            [list(point) for point in path],
            worker_infos[worker_id],
            st_grid_size=grid_size,
            blocked_area=sorted(scenario.blocked_area),
            visited_area=scenario.visited_area_per_worker.get(worker_id, []),
        )
        if not check["feasible"]:
            raise RuntimeError(f"infeasible adapted route for {worker_id}: {check['info']}")
        for x, y, timestamp in path:
            coverage[x, y, timestamp] = 1
    covered_count, entropy, objective = compute_hierarchical_entropy(coverage, granularity_parameters(grid_size))
    cost = compute_cost(dict(worker_paths), dict(worker_infos), float(task_settings["reward_per_step"]))
    priority_covered = sum(
        1 for x, y, _ in np.argwhere(coverage > 0) if (int(x), int(y)) in scenario.priority_cells
    )
    return {
        "total_cost": round(float(cost["cost"]), 6),
        "covered_count": int(covered_count),
        "entropy": round(float(entropy), 6),
        "objective": round(float(objective), 6),
        "priority_covered_count": int(priority_covered),
        "priority_cell_count": len(scenario.priority_cells),
        "scenario_weighted_utility": round(float(objective) + scenario.priority_weight * priority_covered, 6),
    }
