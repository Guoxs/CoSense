import random
import math
import numpy as np
from typing import List, Tuple, Dict, Set
from collections import defaultdict

from src.baselines.entropy import compute_hierarchical_entropy


Worker = Tuple[int, Tuple[int, int], Tuple[int, int], int, int, float]
GridPosition = Tuple[int, int, int]

def manhattan_dist(p1: Tuple[int, int], p2: Tuple[int, int]) -> int:
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


def estimate_worker_cost(worker: Worker, cost_per_step: float) -> float:
    wid, start, end, t_start, t_end, speed = worker
    min_travel_time = manhattan_dist(start, end) / speed
    available_time = t_end - t_start
    sensing_time = max(0, available_time - min_travel_time)
    return sensing_time * cost_per_step


def generate_feasible_path(
    grid_size: List[int], start: Tuple[int, int], end: Tuple[int, int],
    t_start: int, t_end: int, speed: float
) -> List[GridPosition]:
    path: List[GridPosition] = []
    cur_x, cur_y = start
    cur_t = t_start
    path.append((cur_x, cur_y, cur_t))

    min_time = math.ceil(manhattan_dist(start, end) / speed)
    total_time = t_end - t_start
    if total_time < min_time:
        return []

    slack_time = total_time - min_time
    while slack_time > 0:
        options = []
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx, ny = cur_x + dx, cur_y + dy
            if 0 <= nx < grid_size[0] and 0 <= ny < grid_size[1]:
                dist_to_end = manhattan_dist((nx, ny), end)
                time_left = t_end - (cur_t + 1)
                if math.ceil(dist_to_end / speed) <= time_left:
                    options.append((nx, ny))
        if not options:
            break
        nx, ny = random.choice(options)
        cur_x, cur_y = nx, ny
        cur_t += 1
        slack_time -= 1
        path.append((cur_x, cur_y, cur_t))

    while (cur_x, cur_y) != end and cur_t < t_end:
        if cur_x < end[0]: cur_x += 1
        elif cur_x > end[0]: cur_x -= 1
        elif cur_y < end[1]: cur_y += 1
        elif cur_y > end[1]: cur_y -= 1
        cur_t += 1
        path.append((cur_x, cur_y, cur_t))

    while cur_t < t_end:
        cur_t += 1
        path.append((cur_x, cur_y, cur_t))

    return path


def compute_coverage_gain(
    new_path: List[GridPosition], covered: Set[GridPosition],
    grid_size: List[int], gran_params: List[Tuple[int, int, int]]
) -> float:
    coverage_matrix = np.zeros(grid_size, dtype=int)
    for pos in covered:
        coverage_matrix[pos[0], pos[1], pos[2]] = 1
    Q_old, E_old, old_obj = compute_hierarchical_entropy(coverage_matrix, gran_params)
    for pos in new_path:
        coverage_matrix[pos[0], pos[1], pos[2]] = 1
    Q_new, E_new, new_obj = compute_hierarchical_entropy(coverage_matrix, gran_params)
    return new_obj - old_obj


def greedy_assignment(
    grid_size: List[int], worker_infos: List[Worker], budget: float,
    cost_per_step: float, gran_params: List[Tuple[int, int, int]] = None,
    mode: str = "RN"
) -> Tuple[List[int], Set[GridPosition]]:
    selected_workers = []
    covered = set()
    cost_total = 0
    remaining_workers = worker_infos[:]
    worker_paths = {}

    while remaining_workers and cost_total < budget:
        best_score = -float('inf')
        best_worker = None
        best_path = []
        best_cost = 0

        if mode == "RN":
            worker = random.choice(remaining_workers)
            wid, start, end, t_start, t_end, speed = worker
            path = generate_feasible_path(grid_size, start, end, t_start, t_end, speed)
            if not path:
                remaining_workers.remove(worker)
                continue
            worker_cost = estimate_worker_cost(worker, cost_per_step)
            if cost_total + worker_cost > budget:
                remaining_workers.remove(worker)
                continue
            selected_workers.append(wid)
            covered.update(path)
            worker_paths[wid] = path
            remaining_workers.remove(worker)
            cost_total += worker_cost
            continue

        else:
            for worker in remaining_workers:
                wid, start, end, t_start, t_end, speed = worker
                path = generate_feasible_path(grid_size, start, end, t_start, t_end, speed)
                if not path:
                    continue
                worker_cost = estimate_worker_cost(worker, cost_per_step)
                if cost_total + worker_cost > budget:
                    continue
                if mode == "TVPG":
                    score = compute_coverage_gain(path, covered, grid_size, gran_params)
                elif mode == "TCPG":
                    score = -worker_cost
                else:
                    continue
                if score > best_score:
                    best_score = score
                    best_worker = worker
                    best_path = path
                    best_cost = worker_cost

        if best_worker:
            selected_workers.append(best_worker[0])
            covered.update(best_path)
            worker_paths[best_worker[0]] = best_path
            remaining_workers.remove(best_worker)
            cost_total += best_cost
        else:
            break

    return selected_workers, covered, worker_paths, cost_total
