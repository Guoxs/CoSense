import numpy as np
from typing import List, Tuple, Dict

from src.baselines.entropy import compute_hierarchical_entropy
from src.baselines.greedy import greedy_assignment
from src.baselines.msa import get_msa_baseline_solution
from src.baselines.msagi import get_msagi_baseline_solution
from src.baselines.graph_dp import get_graphdp_baseline_solution
from src.baselines.single_llm import get_single_llm_baseline_solution
from src.baselines.trad_mapus import get_trad_mapus_baseline_solution


def get_baseline_solution(task_settings, worker_infos, method='RN', **kwargs):
    grid_size = task_settings['st_grid_size']
    total_budget = task_settings['total_budget']
    cost_per_step = task_settings['reward_per_step']

    kx = int(np.log2(grid_size[0]))
    ky = int(np.log2(grid_size[1]))
    kt = int(np.log2(grid_size[2]))
    gran_params = [(2**i, 2**j, 2**t) for i, j, t in zip(range(1, kx+1), range(1, ky+1), range(1, kt+1))]

    worker_infos_list = []
    if isinstance(worker_infos, dict):
        for wid, info in worker_infos.items():
            start_pos, end_pos, t_start, t_end, speed = info
            worker_infos_list.append((wid, start_pos, end_pos, t_start, t_end, speed))
    elif isinstance(worker_infos, list):
        worker_infos_list = [worker_infos]
    else:
        return None

    if method in ['RN', 'TVPG', 'TCPG']:
        selected, covered, paths, cost = greedy_assignment(
            grid_size, worker_infos_list, total_budget, cost_per_step, gran_params, mode=method
        )
    elif method == 'MSA':
        return get_msa_baseline_solution(task_settings, worker_infos_list, **kwargs)
    elif method == 'MSAGI':
        return get_msagi_baseline_solution(task_settings, worker_infos_list, **kwargs)
    elif method == 'GraphDP':
        return get_graphdp_baseline_solution(task_settings, worker_infos_list, **kwargs)
    elif method == 'SingleLLM':
        return get_single_llm_baseline_solution(task_settings, worker_infos_list, **kwargs)
    elif method in ('TradMAPUS', 'Trad-MAPUS', 'trad_mapus'):
        if isinstance(worker_infos, dict):
            winfo = worker_infos
        else:
            winfo = {w[0]: w[1:] for w in worker_infos_list}
        return get_trad_mapus_baseline_solution(task_settings, winfo, **kwargs)
    else:
        raise ValueError(f"Unknown method: {method}")

    matrix = np.zeros(grid_size, dtype=int)
    for pos in covered:
        matrix[pos[0], pos[1], pos[2]] = 1
    Q, E, obj = compute_hierarchical_entropy(matrix, gran_params)

    return {
        'selected_workers': selected,
        'worker_paths': paths,
        'total_cost': cost,
        'covered_count': Q,
        'entropy': round(E, 3),
        'objective': round(obj, 3),
    }
