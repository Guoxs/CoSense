"""
Trad-MAPUS: deterministic multi-agent urban sensing baseline.

Mirrors the MAPUS three-stage pipeline without LLMs:
  Phase A — per-worker preference-aware path refinement (GraphDP-style DP + utility)
  Phase B — fairness-aware greedy worker selection under budget
  Phase C — overlap-penalized path re-optimization for conflicting pairs

Designed for ``baselines_comparison.py`` (Scheme A): no Coordinator/Participant agents.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.baselines.assign_core import (
    compute_best_path,
    construct_location_graph,
    select_candidate_positions,
)
from src.baselines.entropy import compute_hierarchical_entropy
from src.core.alignment import cellwise_preference_match
from src.tools import compute_cost
from src.utils import compute_max_overlap


GridPos = Tuple[int, int, int]


@dataclass
class _Worker:
    id: str
    origin: Tuple[int, int]
    destination: Tuple[int, int]
    start_time: int
    end_time: int
    speed: float


def _parse_workers(worker_infos) -> List[_Worker]:
    workers = []
    if isinstance(worker_infos, dict):
        items = worker_infos.items()
    else:
        items = ((w[0], w[1:]) for w in worker_infos)
    for wid, info in items:
        start, end, t_start, t_end, speed = info
        workers.append(
            _Worker(
                id=str(wid),
                origin=(int(start[0]), int(start[1])),
                destination=(int(end[0]), int(end[1])),
                start_time=int(t_start),
                end_time=int(t_end),
                speed=float(speed),
            )
        )
    return workers


def _gran_params(grid_size: List[int]) -> List[Tuple[int, int, int]]:
    kx = int(np.log2(grid_size[0]))
    ky = int(np.log2(grid_size[1]))
    kt = int(np.log2(grid_size[2]))
    return [(2 ** i, 2 ** j, 2 ** t) for i, j, t in zip(range(1, kx + 1), range(1, ky + 1), range(1, kt + 1))]


def _is_valid_worker(worker: _Worker, grid_size: List[int]) -> bool:
    gx, gy, gt = grid_size
    ox, oy = worker.origin
    dx, dy = worker.destination
    if not (0 <= ox < gx and 0 <= oy < gy and 0 <= dx < gx and 0 <= dy < gy):
        return False
    if not (0 <= worker.start_time < gt and 0 <= worker.end_time < gt):
        return False
    if worker.end_time < worker.start_time or worker.speed <= 0:
        return False
    manhattan = abs(ox - dx) + abs(oy - dy)
    avail = worker.end_time - worker.start_time
    if avail < math.ceil(manhattan / worker.speed):
        return False
    return True


def _worker_as_participant(worker: _Worker) -> Dict[str, Any]:
    return {
        "origin": worker.origin,
        "destination": worker.destination,
        "start_time": worker.start_time,
        "end_time": worker.end_time,
        "speed": worker.speed,
    }


def _greedy_interval_path(worker: _Worker, grid_size: List[int]) -> List[GridPos]:
    """One grid step (or stay) per interval toward the destination."""
    gx, gy, _gt = grid_size
    x, y = worker.origin
    dx, dy = worker.destination
    path: List[GridPos] = []
    for t in range(worker.start_time, worker.end_time + 1):
        path.append((x, y, t))
        if t == worker.end_time:
            break
        best = (x, y)
        best_dist = abs(x - dx) + abs(y - dy)
        for nx, ny in ((x, y), (x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if 0 <= nx < gx and 0 <= ny < gy:
                d = abs(nx - dx) + abs(ny - dy)
                if d < best_dist:
                    best_dist = d
                    best = (nx, ny)
        x, y = best
    return path


def _path_cells(path: List[GridPos]) -> Set[GridPos]:
    return {(int(p[0]), int(p[1]), int(p[2])) for p in path}


def _pair_overlap(path_a: List[GridPos], path_b: List[GridPos]) -> float:
    s1, s2 = _path_cells(path_a), _path_cells(path_b)
    union = len(s1 | s2)
    return len(s1 & s2) / float(union) if union > 0 else 0.0


def _path_utility(
    path: List[GridPos],
    grid_size: List[int],
    preferences: Dict[str, float],
    geo_df: Optional[pd.DataFrame],
    utility_lambda: float,
) -> float:
    if not path:
        return 0.0
    lam = utility_lambda
    pref_score = 0.0
    if geo_df is not None and not geo_df.empty and preferences:
        try:
            pref_score = cellwise_preference_match(geo_df, path, preferences)
        except Exception:
            pref_score = 0.0
    total_cells = grid_size[0] * grid_size[1] * grid_size[2]
    unique_cells = len(_path_cells(path))
    coverage_score = unique_cells / total_cells if total_cells > 0 else 0.0
    return lam * pref_score + (1.0 - lam) * coverage_score


def _interval_path_valid(path: List[GridPos], worker: _Worker, grid_size: List[int]) -> bool:
    """Validate one-position-per-interval paths (GraphDP/MSA convention).

    Unlike ``check_path_feasibility`` (micro-step + exact destination), baseline
    interval paths may end short of the destination when the trip is physically
    tight; those paths still contribute coverage in GraphDP/MSA/MSAGI.
    """
    if not path:
        return False
    gx, gy, gt = grid_size
    x0, y0, t0 = path[0]
    if (int(x0), int(y0)) != worker.origin or int(t0) != worker.start_time:
        return False
    for i in range(1, len(path)):
        x1, y1, t1 = (int(path[i - 1][0]), int(path[i - 1][1]), int(path[i - 1][2]))
        x2, y2, t2 = (int(path[i][0]), int(path[i][1]), int(path[i][2]))
        if t2 != t1 + 1:
            return False
        if abs(x2 - x1) + abs(y2 - y1) > 1:
            return False
        if not (0 <= x2 < gx and 0 <= y2 < gy and 0 <= t2 < gt):
            return False
    return int(path[-1][2]) == worker.end_time


def _coverage_metrics(
    worker_paths: Dict[str, List[GridPos]],
    grid_size: List[int],
    alpha: float = 0.5,
) -> Dict[str, float]:
    """Coverage objective aligned with GraphDP/MSA/MSAGI (no strict destination gate)."""
    A = np.zeros(grid_size, dtype=int)
    gx, gy, gt = grid_size
    for path in worker_paths.values():
        for x, y, t in path:
            xi, yi, ti = int(x), int(y), int(t)
            if 0 <= xi < gx and 0 <= yi < gy and 0 <= ti < gt:
                A[xi, yi, ti] = 1
    gran_params = _gran_params(grid_size)
    Q, E, obj = compute_hierarchical_entropy(A, gran_params, alpha)
    return {"covered_count": int(Q), "entropy": float(E), "objective": float(obj)}


def _apply_node_weights(
    nodes: List[Dict],
    geo_df: Optional[pd.DataFrame],
    preferences: Dict[str, float],
    utility_lambda: float,
    forbidden: Set[GridPos],
    overlap_mu: float,
) -> None:
    for node in nodes:
        loc = node["loc"]
        t = node["t"]
        key = (int(loc[0]), int(loc[1]), int(t))
        bonus = 0.0
        if geo_df is not None and not geo_df.empty and preferences and utility_lambda > 0:
            try:
                bonus = cellwise_preference_match(
                    geo_df, [(key[0], key[1], key[2])], preferences
                )
            except Exception:
                bonus = 0.0
        node["cov"] = float(node["cov"]) + utility_lambda * bonus
        if key in forbidden:
            node["cov"] -= overlap_mu


def _dp_path(
    worker: _Worker,
    grid_size: List[int],
    A: np.ndarray,
    gran_params: List[Tuple[int, int, int]],
    alpha: float,
    geo_df: Optional[pd.DataFrame],
    preferences: Dict[str, float],
    utility_lambda: float,
    forbidden: Optional[Set[GridPos]] = None,
    overlap_mu: float = 1.0,
) -> List[GridPos]:
    forbidden = forbidden or set()
    candidates = select_candidate_positions(_worker_as_participant(worker), tuple(grid_size))
    if not candidates:
        return []
    nodes, edges, src, sink_layer, dst = construct_location_graph(
        _worker_as_participant(worker), candidates, A, gran_params, alpha
    )
    if src is None or not sink_layer:
        return []
    _apply_node_weights(
        nodes, geo_df, preferences, utility_lambda, forbidden, overlap_mu
    )
    path_idx, _ = compute_best_path(nodes, edges, src, sink_layer, dst)
    if not path_idx:
        return []
    return [(nodes[i]["loc"][0], nodes[i]["loc"][1], nodes[i]["t"]) for i in path_idx]


def _phase_a_refine_paths(
    workers: List[_Worker],
    grid_size: List[int],
    gran_params: List[Tuple[int, int, int]],
    alpha: float,
    worker_profiles: Dict[str, Dict],
    geo_df: Optional[pd.DataFrame],
    worker_infos: Dict,
    max_refine_iterations: int,
    utility_lambda: float,
    sequential_memory: bool = True,
) -> Dict[str, List[GridPos]]:
    """Phase A: per-worker iterative DP refinement."""
    A_global = np.zeros(grid_size, dtype=int)
    solutions: Dict[str, List[GridPos]] = {}

    for worker in workers:
        if not _is_valid_worker(worker, grid_size):
            continue
        prefs = (worker_profiles.get(worker.id) or {}).get("preferences", {})
        R_star = _greedy_interval_path(worker, grid_size)
        if not _interval_path_valid(R_star, worker, grid_size):
            R_star = _dp_path(
                worker, grid_size, A_global, gran_params, alpha, geo_df, prefs, utility_lambda
            )
        if not R_star or not _interval_path_valid(R_star, worker, grid_size):
            continue
        u_star = _path_utility(R_star, grid_size, prefs, geo_df, utility_lambda)

        for _ in range(1, max_refine_iterations + 1):
            A_local = A_global.copy() if sequential_memory else np.zeros(grid_size, dtype=int)
            for x, y, t in R_star:
                A_local[int(x), int(y), int(t)] = max(A_local[int(x), int(y), int(t)], 1)

            R_i = _dp_path(
                worker, grid_size, A_local, gran_params, alpha, geo_df, prefs, utility_lambda
            )
            if not R_i or not _interval_path_valid(R_i, worker, grid_size):
                continue
            u_i = _path_utility(R_i, grid_size, prefs, geo_df, utility_lambda)
            if u_i > u_star:
                R_star, u_star = R_i, u_i

        solutions[worker.id] = R_star
        for x, y, t in R_star:
            A_global[int(x), int(y), int(t)] = 1

    return solutions


def _deterministic_tiebreak(
    tied: List[str],
    delta_phi: Dict[str, float],
    delta_f: Dict[str, float],
) -> str:
    return max(
        tied,
        key=lambda u: (delta_f.get(u, 0.0), delta_phi.get(u, 0.0), u),
    )


def _phase_b_selection(
    candidate_paths: Dict[str, List[GridPos]],
    worker_infos: Dict,
    task_settings: Dict,
    selection_history: Dict[str, int],
    beta: float,
    epsilon: float,
    enable_fairness: bool,
    alpha: float = 0.5,
) -> Dict[str, List[GridPos]]:
    """Phase B: greedy budget-constrained selection (Algorithm 2, no LLM)."""
    budget = float(task_settings["total_budget"])
    cost_per_step = float(task_settings.get("reward_per_step", 1.0))
    st_grid_size = task_settings["st_grid_size"]

    worker_costs = {}
    for wid, path in candidate_paths.items():
        cr = compute_cost({wid: path}, {wid: worker_infos[wid]}, cost_per_step)
        worker_costs[wid] = float(cr["cost"])

    selected: Dict[str, List[GridPos]] = {}
    budget_rem = budget

    def current_obj() -> float:
        if not selected:
            return 0.0
        mr = _coverage_metrics(selected, list(st_grid_size), alpha=alpha)
        return float(mr["objective"])

    valid_workers = list(candidate_paths.keys())

    while budget_rem > 0:
        feasible = [
            w for w in valid_workers
            if w not in selected and worker_costs.get(w, float("inf")) <= budget_rem
        ]
        if not feasible:
            break

        curr_obj_val = current_obj()
        delta_phi = {}
        delta_f = {}
        for u in feasible:
            tmp = dict(selected)
            tmp[u] = candidate_paths[u]
            mr = _coverage_metrics(tmp, list(st_grid_size), alpha=alpha)
            delta_phi[u] = float(mr["objective"]) - curr_obj_val
            delta_f[u] = 1.0 / (1.0 + selection_history.get(u, 0))

        phi_vals = np.array([delta_phi[u] for u in feasible])
        phi_min, phi_max = phi_vals.min(), phi_vals.max()
        phi_norm = {
            u: (phi_vals[i] - phi_min) / (phi_max - phi_min) if phi_max > phi_min else 0.5
            for i, u in enumerate(feasible)
        }

        if enable_fairness:
            f_vals = np.array([delta_f[u] for u in feasible])
            f_min, f_max = f_vals.min(), f_vals.max()
            f_norm = {
                u: (f_vals[i] - f_min) / (f_max - f_min) if f_max > f_min else 0.5
                for i, u in enumerate(feasible)
            }
            scores = {u: beta * phi_norm[u] + (1.0 - beta) * f_norm[u] for u in feasible}
            max_score = max(scores.values())
            tied = [u for u in feasible if scores[u] >= max_score - epsilon]
            u_star = tied[0] if len(tied) == 1 else _deterministic_tiebreak(tied, delta_phi, delta_f)
        else:
            max_phi = max(delta_phi.values())
            tied = [u for u in feasible if delta_phi[u] >= max_phi - epsilon]
            u_star = tied[0] if len(tied) == 1 else max(tied, key=lambda u: delta_phi[u])

        selected[u_star] = candidate_paths[u_star]
        budget_rem -= worker_costs[u_star]

    return selected


def _find_max_overlap_pair(
    paths: Dict[str, List[GridPos]],
    excluded: Set[Tuple[str, str]],
) -> Tuple[str, str, float]:
    max_overlap = 0.0
    best: Tuple[str, str] = ("", "")
    wids = list(paths.keys())
    for i in range(len(wids)):
        for j in range(i + 1, len(wids)):
            wid1, wid2 = wids[i], wids[j]
            pair = tuple(sorted((wid1, wid2)))
            if pair in excluded:
                continue
            ov = _pair_overlap(paths[wid1], paths[wid2])
            if ov > max_overlap:
                max_overlap = ov
                best = (wid1, wid2)
    return best[0], best[1], max_overlap


def _phase_c_negotiation(
    selected: Dict[str, List[GridPos]],
    worker_infos: Dict,
    task_settings: Dict,
    worker_profiles: Dict[str, Dict],
    geo_df: Optional[pd.DataFrame],
    gran_params: List[Tuple[int, int, int]],
    alpha: float,
    utility_lambda: float,
    max_pair_attempts: int,
    max_nego_rounds: int,
    overlap_threshold: float,
    overlap_mu: float,
) -> Tuple[Dict[str, List[GridPos]], int]:
    """Phase C: overlap reduction via penalized re-DP."""
    grid_size = task_settings["st_grid_size"]
    refined = {wid: list(path) for wid, path in selected.items()}
    failed_pairs: Set[Tuple[str, str]] = set()
    done_pairs: Set[Tuple[str, str]] = set()
    workers_by_id = {w.id: w for w in _parse_workers(worker_infos)}

    for _attempt in range(max_pair_attempts):
        wid1, wid2, max_ov = _find_max_overlap_pair(refined, failed_pairs | done_pairs)
        if not wid1 or max_ov < overlap_threshold:
            break

        pair_key = tuple(sorted((wid1, wid2)))
        success = False
        f_cells_v = _path_cells(refined[wid2])
        f_cells_u = _path_cells(refined[wid1])

        for _round in range(max_nego_rounds):
            w1 = workers_by_id.get(wid1)
            w2 = workers_by_id.get(wid2)
            if w1 is None or w2 is None:
                break

            A_cov = np.zeros(grid_size, dtype=int)
            for wid, path in refined.items():
                if wid in (wid1, wid2):
                    continue
                for x, y, t in path:
                    A_cov[int(x), int(y), int(t)] = 1

            prefs1 = (worker_profiles.get(wid1) or {}).get("preferences", {})
            new_u = _dp_path(
                w1, grid_size, A_cov, gran_params, alpha, geo_df, prefs1, utility_lambda,
                forbidden=f_cells_v, overlap_mu=overlap_mu,
            )
            if new_u and _interval_path_valid(new_u, w1, grid_size):
                ov_after = _pair_overlap(new_u, refined[wid2])
                if ov_after < _pair_overlap(refined[wid1], refined[wid2]):
                    refined[wid1] = new_u
                    f_cells_u = _path_cells(new_u)
                    success = True

            prefs2 = (worker_profiles.get(wid2) or {}).get("preferences", {})
            new_v = _dp_path(
                w2, grid_size, A_cov, gran_params, alpha, geo_df, prefs2, utility_lambda,
                forbidden=f_cells_u, overlap_mu=overlap_mu,
            )
            if new_v and _interval_path_valid(new_v, w2, grid_size):
                ov_after = _pair_overlap(refined[wid1], new_v)
                if ov_after < _pair_overlap(refined[wid1], refined[wid2]):
                    refined[wid2] = new_v
                    success = True

            if success and _pair_overlap(refined[wid1], refined[wid2]) < overlap_threshold:
                done_pairs.add(pair_key)
                break

        if success:
            done_pairs.add(pair_key)
        else:
            failed_pairs.add(pair_key)

    return refined, len(failed_pairs)


def solve_trad_mapus(
    task_settings: Dict,
    worker_infos: Dict,
    worker_profiles: Optional[Dict[str, Dict]] = None,
    geo_attr_df: Optional[pd.DataFrame] = None,
    selection_history: Optional[Dict[str, int]] = None,
    algorithm_params: Optional[Dict[str, Any]] = None,
    **kwargs,
) -> Dict[str, Any]:
    """
    Run Trad-MAPUS end-to-end.

    Returns the same core fields as other baselines plus ``max_overlap`` and
    ``failed_negotiation_pairs``.
    """
    del kwargs
    params = algorithm_params or {}
    grid_size = list(task_settings["st_grid_size"])
    alpha = float(params.get("alpha", 0.5))
    gran_params = _gran_params(grid_size)

    beta = float(params.get("selection_beta", 0.5))
    epsilon = float(params.get("selection_epsilon", 1e-3))
    max_refine = int(params.get("max_refine_iterations", 5))
    utility_lambda = float(params.get("utility_lambda", 0.5))
    max_nego_rounds = int(params.get("max_negotiation_rounds", 5))
    max_pair_attempts = int(params.get("max_pair_attempts", 10))
    overlap_threshold = float(params.get("overlap_threshold", 1e-3))
    overlap_mu = float(params.get("overlap_penalty_mu", 1.0))
    enable_fairness = bool(params.get("enable_fairness_selection", True))
    enable_negotiation = bool(params.get("enable_negotiation", True))

    if isinstance(worker_infos, dict):
        winfo = worker_infos
    else:
        winfo = {w[0]: w[1:] for w in worker_infos}

    profiles = worker_profiles or {wid: {"preferences": {}} for wid in winfo}
    history = dict(selection_history or {})

    # Phase A
    workers = [w for w in _parse_workers(winfo) if _is_valid_worker(w, grid_size)]
    all_paths = _phase_a_refine_paths(
        workers,
        grid_size,
        gran_params,
        alpha,
        profiles,
        geo_attr_df,
        winfo,
        max_refine,
        utility_lambda,
    )

    if not all_paths:
        return {
            "selected_workers": [],
            "worker_paths": {},
            "total_cost": 0.0,
            "covered_count": 0,
            "entropy": 0.0,
            "objective": 0.0,
            "max_overlap": 0.0,
            "failed_negotiation_pairs": 0,
        }

    # Phase B
    selected = _phase_b_selection(
        all_paths,
        winfo,
        task_settings,
        history,
        beta,
        epsilon,
        enable_fairness,
        alpha=alpha,
    )

    failed_pairs = 0
    if enable_negotiation and len(selected) >= 2:
        selected, failed_pairs = _phase_c_negotiation(
            selected,
            winfo,
            task_settings,
            profiles,
            geo_attr_df,
            gran_params,
            alpha,
            utility_lambda,
            max_pair_attempts,
            max_nego_rounds,
            overlap_threshold,
            overlap_mu,
        )

    cost_per_step = float(task_settings.get("reward_per_step", 1.0))
    cr = compute_cost(selected, {w: winfo[w] for w in selected}, cost_per_step)
    mr = _coverage_metrics(selected, grid_size, alpha=alpha)

    _, _, max_overlap = compute_max_overlap(selected) if len(selected) >= 2 else ("", "", 0.0)

    return {
        "selected_workers": list(selected.keys()),
        "worker_paths": {wid: [(int(x), int(y), int(t)) for x, y, t in p] for wid, p in selected.items()},
        "total_cost": float(cr["cost"]),
        "covered_count": int(mr["covered_count"]),
        "entropy": round(float(mr["entropy"]), 3),
        "objective": round(float(mr["objective"]), 3),
        "max_overlap": round(float(max_overlap), 4),
        "failed_negotiation_pairs": failed_pairs,
    }


def get_trad_mapus_baseline_solution(
    task_settings,
    worker_infos,
    worker_profiles=None,
    geo_attr_df=None,
    selection_history=None,
    algorithm_params=None,
    **kwargs,
):
    """Entry point for ``get_baseline_solution(..., method='TradMAPUS')``."""
    return solve_trad_mapus(
        task_settings,
        worker_infos,
        worker_profiles=worker_profiles,
        geo_attr_df=geo_attr_df,
        selection_history=selection_history,
        algorithm_params=algorithm_params,
        **kwargs,
    )
