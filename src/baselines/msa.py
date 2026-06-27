# Multi-start Simulated Annealing (MSA) Baseline for TOPTWMV
import random
import math
import numpy as np
from typing import List, Tuple, Dict, Set
from collections import defaultdict
import copy

from src.baselines.entropy import compute_hierarchical_entropy


Worker = Tuple[int, Tuple[int, int], Tuple[int, int], int, int, float]  # (id, start_pos, end_pos, start_time, end_time, speed)
GridPosition = Tuple[int, int, int]


def manhattan_dist(p1: Tuple[int, int], p2: Tuple[int, int]) -> int:
    """Calculate Manhattan distance between two points."""
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


def estimate_worker_cost(worker: Worker, cost_per_step: float) -> float:
    """Estimate the cost for a worker based on their sensing time."""
    wid, start, end, t_start, t_end, speed = worker
    min_travel_time = manhattan_dist(start, end) / speed
    available_time = t_end - t_start
    sensing_time = max(0, available_time - min_travel_time)
    return sensing_time * cost_per_step


def generate_feasible_path(
    grid_size: List[int],
    start: Tuple[int, int],
    end: Tuple[int, int],
    t_start: int,
    t_end: int,
    speed: float
) -> List[GridPosition]:
    """Generate a feasible path from start to end within time constraints."""
    path: List[GridPosition] = []
    cur_x, cur_y = start
    cur_t = t_start
    path.append((cur_x, cur_y, cur_t))

    # Calculate minimum time required to reach end
    min_time = math.ceil(manhattan_dist(start, end) / speed)
    total_time = t_end - t_start
    if total_time < min_time:
        return []  # infeasible

    slack_time = total_time - min_time

    while slack_time > 0:
        # Generate random move but ensure feasibility
        options = []
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx, ny = cur_x + dx, cur_y + dy
            if 0 <= nx < grid_size[0] and 0 <= ny < grid_size[1]:
                dist_to_end = manhattan_dist((nx, ny), end)
                time_left = t_end - (cur_t + 1)
                # Check feasibility after move
                if math.ceil(dist_to_end / speed) <= time_left:
                    options.append((nx, ny))

        if not options:
            break  # No safe detour, go to end directly
        nx, ny = random.choice(options)
        cur_x, cur_y = nx, ny
        cur_t += 1
        slack_time -= 1
        path.append((cur_x, cur_y, cur_t))

    # Move directly to end
    while (cur_x, cur_y) != end and cur_t < t_end:
        if cur_x < end[0]:
            cur_x += 1
        elif cur_x > end[0]:
            cur_x -= 1
        elif cur_y < end[1]:
            cur_y += 1
        elif cur_y > end[1]:
            cur_y -= 1
        cur_t += 1
        path.append((cur_x, cur_y, cur_t))

    # If still have time left, wait at end
    while cur_t < t_end:
        cur_t += 1
        path.append((cur_x, cur_y, cur_t))

    return path


def compute_solution_objective(
    selected_workers: List[int],
    worker_infos: List[Worker],
    worker_paths: Dict[int, List[GridPosition]],
    grid_size: List[int],
    gran_params: List[Tuple[int, int, int]]
) -> float:
    """Compute the objective value for a solution."""
    covered = set()
    for wid in selected_workers:
        if wid in worker_paths:
            covered.update(worker_paths[wid])

    if not covered:
        return 0.0

    coverage_matrix = np.zeros(grid_size, dtype=int)
    for pos in covered:
        coverage_matrix[pos[0], pos[1], pos[2]] = 1

    Q, E, obj = compute_hierarchical_entropy(coverage_matrix, gran_params)
    return obj


def compute_solution_cost(
    selected_workers: List[int],
    worker_infos: List[Worker],
    cost_per_step: float
) -> float:
    """Compute the total cost of a solution."""
    worker_dict = {w[0]: w for w in worker_infos}
    total_cost = 0.0
    for wid in selected_workers:
        if wid in worker_dict:
            total_cost += estimate_worker_cost(worker_dict[wid], cost_per_step)
    return total_cost


def generate_initial_solution(
    worker_infos: List[Worker],
    grid_size: List[int],
    budget: float,
    cost_per_step: float
) -> Tuple[List[int], Dict[int, List[GridPosition]], float]:
    """Generate initial solution using greedy approach."""
    selected_workers = []
    worker_paths = {}
    total_cost = 0.0

    # Shuffle workers for randomness
    shuffled_workers = worker_infos[:]
    random.shuffle(shuffled_workers)

    for worker in shuffled_workers:
        wid, start, end, t_start, t_end, speed = worker
        worker_cost = estimate_worker_cost(worker, cost_per_step)

        if total_cost + worker_cost <= budget:
            path = generate_feasible_path(grid_size, start, end, t_start, t_end, speed)
            if path:
                selected_workers.append(wid)
                worker_paths[wid] = path
                total_cost += worker_cost

    return selected_workers, worker_paths, total_cost


def swap_workers(
    selected_workers: List[int],
    worker_infos: List[Worker],
    grid_size: List[int],
    budget: float,
    cost_per_step: float
) -> Tuple[List[int], Dict[int, List[GridPosition]], float]:
    """Swap operation: remove one worker and add another."""
    if not selected_workers:
        return selected_workers, {}, 0.0

    worker_dict = {w[0]: w for w in worker_infos}
    available_workers = [w for w in worker_infos if w[0] not in selected_workers]

    if not available_workers:
        return selected_workers, {}, 0.0

    # Remove random worker
    removed_wid = random.choice(selected_workers)
    new_selected = [w for w in selected_workers if w != removed_wid]

    # Add random available worker
    new_worker = random.choice(available_workers)
    new_wid = new_worker[0]

    # Check budget constraint
    current_cost = compute_solution_cost(new_selected, worker_infos, cost_per_step)
    new_worker_cost = estimate_worker_cost(new_worker, cost_per_step)

    if current_cost + new_worker_cost <= budget:
        # Generate path for new worker
        wid, start, end, t_start, t_end, speed = new_worker
        path = generate_feasible_path(grid_size, start, end, t_start, t_end, speed)
        if path:
            new_selected.append(new_wid)
            # Generate all paths
            worker_paths = {}
            for wid in new_selected:
                worker = worker_dict[wid]
                _, start, end, t_start, t_end, speed = worker
                worker_paths[wid] = generate_feasible_path(grid_size, start, end, t_start, t_end, speed)

            total_cost = compute_solution_cost(new_selected, worker_infos, cost_per_step)
            return new_selected, worker_paths, total_cost

    return selected_workers, {}, 0.0


def insert_worker(
    selected_workers: List[int],
    worker_infos: List[Worker],
    grid_size: List[int],
    budget: float,
    cost_per_step: float
) -> Tuple[List[int], Dict[int, List[GridPosition]], float]:
    """Insert operation: add a new worker if budget allows."""
    worker_dict = {w[0]: w for w in worker_infos}
    available_workers = [w for w in worker_infos if w[0] not in selected_workers]

    if not available_workers:
        return selected_workers, {}, 0.0

    new_worker = random.choice(available_workers)
    new_wid = new_worker[0]

    current_cost = compute_solution_cost(selected_workers, worker_infos, cost_per_step)
    new_worker_cost = estimate_worker_cost(new_worker, cost_per_step)

    if current_cost + new_worker_cost <= budget:
        wid, start, end, t_start, t_end, speed = new_worker
        path = generate_feasible_path(grid_size, start, end, t_start, t_end, speed)
        if path:
            new_selected = selected_workers + [new_wid]
            # Generate all paths
            worker_paths = {}
            for wid in new_selected:
                worker = worker_dict[wid]
                _, start, end, t_start, t_end, speed = worker
                worker_paths[wid] = generate_feasible_path(grid_size, start, end, t_start, t_end, speed)

            total_cost = compute_solution_cost(new_selected, worker_infos, cost_per_step)
            return new_selected, worker_paths, total_cost

    return selected_workers, {}, 0.0


def reverse_worker_order(
    selected_workers: List[int],
    worker_infos: List[Worker],
    grid_size: List[int]
) -> Tuple[List[int], Dict[int, List[GridPosition]]]:
    """Reverse operation: reverse the order of selected workers."""
    if len(selected_workers) < 2:
        return selected_workers, {}

    # Reverse the order
    new_selected = selected_workers[::-1]

    # Generate paths (order doesn't affect individual paths but might affect algorithm behavior)
    worker_dict = {w[0]: w for w in worker_infos}
    worker_paths = {}
    for wid in new_selected:
        worker = worker_dict[wid]
        _, start, end, t_start, t_end, speed = worker
        worker_paths[wid] = generate_feasible_path(grid_size, start, end, t_start, t_end, speed)

    return new_selected, worker_paths


def simulated_annealing(
    worker_infos: List[Worker],
    grid_size: List[int],
    budget: float,
    cost_per_step: float,
    gran_params: List[Tuple[int, int, int]],
    initial_temp: float = 1000.0,
    cooling_rate: float = 0.95,
    min_temp: float = 0.01,
    max_iterations: int = 1000
) -> Tuple[List[int], Dict[int, List[GridPosition]], float, float]:
    """Single run of simulated annealing."""

    # Generate initial solution
    current_solution, current_paths, current_cost = generate_initial_solution(
        worker_infos, grid_size, budget, cost_per_step
    )

    if not current_solution:
        return [], {}, 0.0, 0.0

    current_obj = compute_solution_objective(
        current_solution, worker_infos, current_paths, grid_size, gran_params
    )

    best_solution = current_solution[:]
    best_paths = copy.deepcopy(current_paths)
    best_obj = current_obj
    best_cost = current_cost

    temperature = initial_temp

    for iteration in range(max_iterations):
        if temperature < min_temp:
            break

        # Choose random operation
        operation = random.choice(['swap', 'insert', 'reverse'])

        if operation == 'swap':
            new_solution, new_paths, new_cost = swap_workers(
                current_solution, worker_infos, grid_size, budget, cost_per_step
            )
        elif operation == 'insert':
            new_solution, new_paths, new_cost = insert_worker(
                current_solution, worker_infos, grid_size, budget, cost_per_step
            )
        else:  # reverse
            new_solution, new_paths = reverse_worker_order(
                current_solution, worker_infos, grid_size
            )
            new_cost = current_cost  # Cost doesn't change with reordering

        # Skip if operation failed or empty solution
        if not new_solution or not new_paths:
            temperature *= cooling_rate
            continue

        new_obj = compute_solution_objective(
            new_solution, worker_infos, new_paths, grid_size, gran_params
        )

        # Accept or reject the new solution
        delta = new_obj - current_obj

        if delta > 0 or random.random() < math.exp(delta / temperature):
            current_solution = new_solution
            current_paths = new_paths
            current_obj = new_obj
            current_cost = new_cost

            # Update best solution
            if new_obj > best_obj:
                best_solution = new_solution[:]
                best_paths = copy.deepcopy(new_paths)
                best_obj = new_obj
                best_cost = new_cost

        temperature *= cooling_rate

    return best_solution, best_paths, best_obj, best_cost


def multi_start_simulated_annealing(
    worker_infos: List[Worker],
    grid_size: List[int],
    budget: float,
    cost_per_step: float,
    gran_params: List[Tuple[int, int, int]],
    num_starts: int = 10,
    initial_temp: float = 1000.0,
    cooling_rate: float = 0.95,
    min_temp: float = 0.01,
    max_iterations: int = 1000
) -> Tuple[List[int], Dict[int, List[GridPosition]], float]:
    """Multi-start simulated annealing algorithm."""

    best_solution = []
    best_paths = {}
    best_obj = -float('inf')
    best_cost = 0.0

    for start in range(num_starts):
        # Set different random seed for each start
        random.seed(start * 42)

        solution, paths, obj, cost = simulated_annealing(
            worker_infos, grid_size, budget, cost_per_step, gran_params,
            initial_temp, cooling_rate, min_temp, max_iterations
        )

        if obj > best_obj:
            best_solution = solution
            best_paths = paths
            best_obj = obj
            best_cost = cost

    return best_solution, best_paths, best_cost


def get_msa_baseline_solution(task_settings, worker_infos, **kwargs):
    """Main function to get MSA baseline solution."""
    grid_size = task_settings['st_grid_size']
    total_budget = task_settings['total_budget']
    cost_per_step = task_settings['reward_per_step']

    kx, ky, kt = int(np.log2(grid_size[0])), int(np.log2(grid_size[1])), int(np.log2(grid_size[2]))
    gran_params = [(2**i, 2**j, 2**t) for i, j, t in zip(range(1, kx+1), range(1, ky+1), range(1,kt+1))]

    # MSA parameters (can be customized via kwargs)
    num_starts = kwargs.get('num_starts', 10)
    initial_temp = kwargs.get('initial_temp', 1000.0)
    cooling_rate = kwargs.get('cooling_rate', 0.95)
    min_temp = kwargs.get('min_temp', 0.01)
    max_iterations = kwargs.get('max_iterations', 1000)

    selected, paths, cost = multi_start_simulated_annealing(
        worker_infos, grid_size, total_budget, cost_per_step, gran_params,
        num_starts, initial_temp, cooling_rate, min_temp, max_iterations
    )

    # Compute final metrics
    covered = set()
    for path in paths.values():
        covered.update(path)

    matrix = np.zeros(grid_size, dtype=int)
    for pos in covered:
        matrix[pos[0], pos[1], pos[2]] = 1

    Q, E, obj = compute_hierarchical_entropy(matrix, gran_params)

    # Keep worker IDs as-is (they may be strings containing non-numeric characters like trip IDs)
    selected_workers = selected

    baseline_solution = {
        'selected_workers': selected_workers,
        'worker_paths': paths,
        'total_cost': cost,
        'covered_count': Q,
        'entropy': round(E, 3),
        'objective': round(obj, 3),
    }

    return baseline_solution
