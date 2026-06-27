import numpy as np
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def _expand_segment_4neigh_with_speed(
    p1: Tuple[int, int, int],
    p2: Tuple[int, int, int],
    speed: float,
) -> List[Tuple[int, int, int]]:
    """
    Expand a segment (p1 -> p2) into 4-neighborhood micro-steps.

    Time is allowed to be non-decreasing and may repeat when speed > 1,
    matching the project's "micro-step" representation (multiple moves in one time step).
    """
    x1, y1, t1 = int(p1[0]), int(p1[1]), int(p1[2])
    x2, y2, t2 = int(p2[0]), int(p2[1]), int(p2[2])

    if t2 < t1:
        return []

    speed_i = int(round(float(speed))) if speed is not None else 1
    speed_i = max(1, speed_i)

    dx = x2 - x1
    dy = y2 - y1
    dist = abs(dx) + abs(dy)
    delta_t = t2 - t1

    # Can't traverse dist with available micro-steps.
    if dist > speed_i * max(1, delta_t):
        return []

    points: List[Tuple[int, int, int]] = [(x1, y1, t1)]

    # Plan unit moves (x first then y) deterministically.
    moves: List[Tuple[int, int]] = []
    if dx != 0:
        step_x = 1 if dx > 0 else -1
        moves.extend([(step_x, 0)] * abs(dx))
    if dy != 0:
        step_y = 1 if dy > 0 else -1
        moves.extend([(0, step_y)] * abs(dy))

    cur_x, cur_y = x1, y1
    # Assign each micro-step a (possibly repeated) integer time.
    for k, (mx, my) in enumerate(moves, start=1):
        cur_x += mx
        cur_y += my
        micro_time = t1 + int(k / speed_i)  # matches participant shortest-path discretization
        micro_time = min(micro_time, t2)
        points.append((cur_x, cur_y, micro_time))

    # If we arrived early, wait (stay) to reach t2.
    if points[-1][2] < t2:
        wx, wy, wt = points[-1]
        for tt in range(wt + 1, t2 + 1):
            points.append((wx, wy, tt))

    # Ensure exact endpoint (x2,y2,t2).
    if points[-1] != (x2, y2, t2):
        points.append((x2, y2, t2))

    return points


def _interpolate_path_4neigh(worker_path: list, speed: float) -> list:
    """
    Ensure consecutive points are 4-neighborhood moves (or stay),
    inserting intermediate micro-steps when needed (common when speed > 1).
    """
    if not worker_path or len(worker_path) < 2:
        return worker_path

    # Keep original order; only coerce types.
    path = [(int(p[0]), int(p[1]), int(p[2])) for p in worker_path]
    out: List[Tuple[int, int, int]] = [path[0]]
    for p2 in path[1:]:
        p1 = out[-1]
        # If already adjacent (or same), keep.
        if (abs(p2[0] - p1[0]) + abs(p2[1] - p1[1])) <= 1 and int(p2[2]) >= int(p1[2]):
            out.append((int(p2[0]), int(p2[1]), int(p2[2])))
            continue

        expanded = _expand_segment_4neigh_with_speed(p1, p2, speed)
        if not expanded:
            # Give up; keep the original point to let feasibility checker report details.
            out.append((int(p2[0]), int(p2[1]), int(p2[2])))
            continue
        out.extend(expanded[1:])  # drop duplicated start

    return [list(p) for p in out]


def check_path_feasibility(
    worker_path: list,
    worker_info: list,
    st_grid_size: tuple = None,
    blocked_area: Optional[List[tuple]] = [],
    visited_area: Optional[List[tuple]] = [],
    speed_reduction_ratio: float = 1.0
) -> dict:
    results = {'feasible': True, 'info': ''}

    if len(worker_path) < 2:
        results['feasible'] = False
        results['info'] = 'Path length less than 2, not a valid path.'
        return results

    [origin, destination, t_dep, t_arr, speed] = worker_info
    speed = speed * speed_reduction_ratio

    blocked_area = [tuple(area) for area in blocked_area] if blocked_area else []
    visited_area = [tuple(area) for area in visited_area] if visited_area else []

    # When speed > 1, valid paths may contain "micro-steps" with repeated integer t.
    # We keep user/LLM order (sorting would destroy within-t ordering) and interpolate jumps if needed.
    worker_path = _interpolate_path_4neigh(worker_path, speed)

    if not (worker_path[0][0] == origin[0] and worker_path[0][1] == origin[1] and int(worker_path[0][2]) == t_dep):
        results['feasible'] = False
        results['info'] += f"Path does not start from origin {origin} with departure time step {t_dep}."

    if not (worker_path[-1][0] == destination[0] and worker_path[-1][1] == destination[1] and int(worker_path[-1][2]) == t_arr):
        results['feasible'] = False
        results['info'] += f" Path does not end at destination {destination} with arrival time step {t_arr}."

    for area in visited_area:
        if area not in [(p[0], p[1]) for p in worker_path]:
            results['feasible'] = False
            results['info'] += f" Required mid-path area {area} not visited in the path."

    if st_grid_size:
        grid_x, grid_y, time_step_num = st_grid_size
        for (x, y, t) in worker_path:
            if not (0 <= x < grid_x and 0 <= y < grid_y):
                results['feasible'] = False
                results['info'] += f" Point ({x}, {y}, {t}) is out of grid bounds: X [0, {grid_x}), Y [0, {grid_y})."
            if not (0 <= t < time_step_num):
                results['feasible'] = False
                results['info'] += f" Time t={t} of point ({x}, {y}, {t}) is out of time step bounds [0, {time_step_num})."

    speed_i = int(round(float(speed))) if speed is not None else 1
    speed_i = max(1, speed_i)

    micro_steps_in_t = 0
    current_t = int(worker_path[0][2])

    for i in range(1, len(worker_path)):
        (x1, y1, t1), (x2, y2, t2) = worker_path[i-1], worker_path[i]
        t1, t2 = int(t1), int(t2)

        if (x1, y1) in blocked_area:
            results['feasible'] = False
            results['info'] += f" Point ({x1}, {y1}) is in blocked area. Consider rerouting the path."

        if (t1 < t_dep) or (t1 > t_arr):
            results['feasible'] = False
            results['info'] += f" Time {t1} of point ({x1}, {y1}) is out of bounds [{t_dep}, {t_arr}]."

        if (t2 < t_dep) or (t2 > t_arr):
            results['feasible'] = False
            results['info'] += f" Time {t2} of point ({x2}, {y2}) is out of bounds [{t_dep}, {t_arr}]."

        if t2 < t1:
            results['feasible'] = False
            results['info'] += f" Time decreases between {worker_path[i-1]} and {worker_path[i]}."

        # Only allow 4-neighborhood move (or stay) per micro-step.
        manhattan_dist = abs(int(x2) - int(x1)) + abs(int(y2) - int(y1))
        if manhattan_dist > 1:
            results['feasible'] = False
            results['info'] += f" Non-4-neighborhood move between {worker_path[i-1]} and {worker_path[i]}."

        # Enforce at most `speed` micro-steps per integer time step.
        if t1 != current_t:
            current_t = t1
            micro_steps_in_t = 0

        # Count this transition as one micro-step staying within t1 (when t2 == t1) or consuming the remaining budget.
        micro_steps_in_t += 1
        if micro_steps_in_t > speed_i:
            results['feasible'] = False
            results['info'] += f" Too many micro-steps at time t={current_t} (>{speed_i}); speed constraint violated."

    return results


def compute_metrics(worker_paths: dict, worker_infos: dict, st_grid_size: tuple, alpha: float = 0.5) -> dict:
    def safe_log2(x):
        return 0.0 if x == 0 else np.log2(x)

    def compute_hierarchical_entropy(A, gran_params):
        X, Y, T = A.shape
        Q = float(A.sum())
        if Q == 0:
            return 0.0

        kmax = len(gran_params)
        max_logs = []
        for (Ik, Jk, Tk) in gran_params:
            max_logs.append(safe_log2(Ik * Jk * Tk))
        base_max = max_logs[0]

        E_sum = 0.0
        for idx, (Ik, Jk, Tk) in enumerate(gran_params):
            fx = X // Ik
            fy = Y // Jk
            ft = T // Tk
            A_k = A.reshape(Ik, fx, Jk, fy, Tk, ft).sum(axis=(1, 3, 5))
            p = A_k / Q
            mask = (p > 0)
            p_nonzero = p[mask]
            E_k = -float((p_nonzero * np.log2(p_nonzero)).sum())
            w_k = (base_max / max_logs[idx]) if (max_logs[idx] > 0) else 0.0
            E_sum += w_k * E_k

        return E_sum / kmax

    results = {
        'covered_count': 0,
        'entropy': 0.0,
        'objective': 0.0,
        'info': ''
    }
    ST_grid = np.zeros(st_grid_size, dtype=int)
    worker_ids = set(worker_infos.keys())

    for worker_id, traces in worker_paths.items():
        if worker_id not in worker_ids:
            results['info'] += f'Worker ID {worker_id} not found in all worker infos.\n'
            continue
        # Use interpolated (micro-step) path for both feasibility and coverage counting.
        _, _, _, _, speed = worker_infos[worker_id]
        traces_interp = _interpolate_path_4neigh(traces, speed)
        path_feasibility = check_path_feasibility(
            traces_interp,
            worker_infos[worker_id],
            st_grid_size=st_grid_size,
        )
        if not path_feasibility['feasible']:
            results['info'] += f'Worker ID {worker_id} path is not feasible: {path_feasibility["info"]}\n'
            continue
        # Coverage is defined as UNIQUE covered (x,y,t) cells (binary occupancy).
        for (x, y, t) in traces_interp:
            ST_grid[int(x), int(y), int(t)] = 1

    kx = int(np.log2(st_grid_size[0]))
    ky = int(np.log2(st_grid_size[1]))
    kt = int(np.log2(st_grid_size[2]))
    gran_params = [(2**i, 2**j, 2**t) for i, j, t in zip(range(1, kx+1), range(1, ky+1), range(1, kt+1))]

    results['entropy'] = compute_hierarchical_entropy(ST_grid, gran_params)
    results['covered_count'] = int(ST_grid.sum())
    results['objective'] = alpha * results['entropy'] + (1 - alpha) * safe_log2(results['covered_count'])
    return results


def compute_cost(worker_paths: dict, worker_infos: dict, cost_per_step: float) -> dict:
    results = {'cost': 0.0, 'info': ''}

    for worker_id, traces in worker_paths.items():
        if worker_id not in worker_infos:
            results['info'] += f'Worker ID {worker_id} not found in all worker infos.\n'
            continue

        # For cost we only need the time span; use interpolated path to be robust to sparse/jumpy inputs.
        [origin, destination, t_dep, t_arr, speed] = worker_infos[worker_id]
        traces_interp = _interpolate_path_4neigh(traces, speed)
        sorted_traces = sorted(traces_interp, key=lambda x: int(x[2]))

        min_dist = abs(origin[0] - destination[0]) + abs(origin[1] - destination[1])
        min_time = min_dist / speed
        actual_cost_time = sorted_traces[-1][2] - sorted_traces[0][2]
        additional_cost_time = actual_cost_time - min_time

        if additional_cost_time < 0:
            results['info'] += f'Worker ID {worker_id} has negative additional cost time. Skipped.\n'
            continue

        results['cost'] += additional_cost_time * cost_per_step

    return results


def draw_solution(
    solution: dict,
    solution_type: str,
    st_grid_size: list,
    save_path: str,
    blocked_area: Optional[List[tuple]] = None,
    visited_area: Optional[List[tuple]] = None,
):
    width, height = st_grid_size[0], st_grid_size[1]
    worker_paths = solution['worker_paths']
    metrics = solution['metrics']

    def _speed_for_worker(wid) -> int:
        """
        Prefer per-worker speed if provided; otherwise fall back to a safe value
        that still expands spatial jumps for plotting.
        """
        try:
            if 'worker_infos' in solution and wid in solution['worker_infos']:
                s = solution['worker_infos'][wid][4]
                return max(1, int(round(float(s))))
        except Exception:
            pass

        # Fallback: pick a speed large enough to interpolate spatial jumps
        # without relying on time semantics (plot uses x/y only).
        path = worker_paths.get(wid, [])
        max_jump = 1
        for a, b in zip(path, path[1:]):
            try:
                max_jump = max(max_jump, abs(int(b[0]) - int(a[0])) + abs(int(b[1]) - int(a[1])))
            except Exception:
                continue
        return max(1, max_jump)

    # Precompute interpolated paths once; use for both heatmap and line plot.
    interp_paths = {}
    for wid, path in worker_paths.items():
        interp_paths[wid] = _interpolate_path_4neigh(path, _speed_for_worker(wid))

    metrics_str = f"objective: {metrics['objective']:.3f}, covered_count: {metrics['covered_count']}, \n"
    metrics_str += f"entropy: {metrics['entropy']:.3f}, cost: {metrics['cost']}"

    # Add alignment score if available
    if 'alignment' in solution:
        metrics_str += f", alignment: {solution['alignment']:.4f}"

    coverage = np.zeros((height, width), dtype=int)
    # Draw using interpolated (micro-step) paths so speed>1 doesn't "skip" cells visually.
    for _wid, interp in interp_paths.items():
        for x, y, t in interp:
            coverage[y, x] += 1

    if coverage.sum() == 0 and not blocked_area and not visited_area:
        return

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))

    ax0 = axs[0]
    ax0.set_xticks(np.arange(0, width, 1))
    ax0.set_yticks(np.arange(0, height, 1))
    im = ax0.imshow(coverage, cmap='Greens', interpolation='nearest', origin='lower')
    ax0.set_title(f'Coverage Heatmap ({solution_type})')
    ax0.set_xlabel(metrics_str)
    fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)

    if blocked_area:
        for (bx, by) in blocked_area:
            if 0 <= bx < width and 0 <= by < height:
                ax0.add_patch(plt.Rectangle(
                    (bx - 0.5, by - 0.5), 1, 1,
                    facecolor='red', edgecolor='darkred', linewidth=1.5,
                    alpha=0.85, zorder=10,
                ))

    if visited_area:
        for (vx, vy) in visited_area:
            if 0 <= vx < width and 0 <= vy < height:
                ax0.add_patch(plt.Rectangle(
                    (vx - 0.5, vy - 0.5), 1, 1,
                    fill=False, edgecolor='darkblue', linewidth=1.5,
                    alpha=0.9, zorder=11,
                ))

    ax1 = axs[1]
    for y in np.arange(0, height+1):
        ax1.axhline(y=y-0.5, color='gray', linestyle='--', linewidth=0.5)
    for x in np.arange(0, width+1):
        ax1.axvline(x=x-0.5, color='gray', linestyle='--', linewidth=0.5)

    cmap = plt.get_cmap('tab20')
    for idx, (wid, interp) in enumerate(interp_paths.items()):
        path_sorted = sorted(interp, key=lambda p: p[2])
        xs = [p[0] for p in path_sorted]
        ys = [p[1] for p in path_sorted]
        ax1.plot(xs, ys, '-o', markersize=5, color=cmap(idx), label=str(wid))

    blocked_patch = None
    if blocked_area:
        for (bx, by) in blocked_area:
            if 0 <= bx < width and 0 <= by < height:
                rect = plt.Rectangle(
                    (bx - 0.5, by - 0.5), 1, 1,
                    facecolor='red', edgecolor='darkred', linewidth=1.5,
                    alpha=0.85, zorder=5,
                )
                ax1.add_patch(rect)
        blocked_patch = plt.Line2D([0], [0], marker='s', color='red', markersize=8, linestyle='None', label='Blocked Area')

    visit_patch = None
    if visited_area:
        for (vx, vy) in visited_area:
            if 0 <= vx < width and 0 <= vy < height:
                rect = plt.Rectangle(
                    (vx - 0.5, vy - 0.5), 1, 1,
                    fill=False, edgecolor='darkblue', linewidth=1.5,
                    alpha=0.9, zorder=6,
                )
                ax1.add_patch(rect)
        visit_patch = plt.Line2D([0], [0], marker='s', color='blue', markersize=8, linestyle='None', label='Visit Area')

    ax1.set_title(f'Worker Paths ({solution_type})')
    ax1.set_xticks(np.arange(0, width, 1))
    ax1.set_yticks(np.arange(0, height, 1))
    ax1.set_xlim(-0.5, width - 0.5)
    ax1.set_ylim(-0.5, height - 0.5)

    handles, labels = ax1.get_legend_handles_labels()
    if blocked_patch:
        handles.append(blocked_patch)
        labels.append('Blocked Area')
    if visit_patch:
        handles.append(visit_patch)
        labels.append('Visit Area')
    ax1.legend(handles, labels, bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small', ncol=2)

    plt.gca().set_aspect('equal', adjustable='box')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
