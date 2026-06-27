"""GraphDP baseline.

Implementation of the framework from
"Urban Sensing Based on Human Mobility" (Ji et al., UbiComp'16):

- Location selection (paper Figure 5): for each interval, cells reachable from
  the origin that can still reach the destination on time.
- Location graph (paper Figures 8/9): layered DAG with nodes ``(loc, t)`` and
  edges only between consecutive intervals (4-neighbour movement or stay).
- Path computing (paper Eq. 9): DP that maximises the sum of coverage values
  along a path from the origin node to the destination node.
- Participant recruitment: random one-by-one selection followed by replacement.

The output trajectory has **one position per interval** and consecutive
positions differ by at most one cell in Manhattan distance, matching the
format produced by ``MSA`` / ``MSAGI`` and consumed by the rest of MAPUS.
"""

import copy
import math

import numpy as np

from src.baselines.assign_core import (
    compute_best_path,
    construct_location_graph,
    select_candidate_positions,
)
from src.baselines.entropy import compute_hierarchical_entropy, update_global_data


class Participant:
    def __init__(self, data_list):
        self.id = data_list[0]
        self.origin = (int(data_list[1][0]), int(data_list[1][1]))
        self.destination = (int(data_list[2][0]), int(data_list[2][1]))
        # Times are *interval indices* (NOT minutes), aligned with MSA conventions.
        self.start_time = int(data_list[3])
        self.end_time = int(data_list[4])
        # Speed is grid cells per interval; used only for feasibility checks.
        self.speed = float(data_list[5])

        self.reward = 0.0
        # ``trajectories`` is a list of (x, y, t_interval) triples with exactly
        # one entry per interval in [start_time, end_time] when assigned.
        self.trajectories = []


class GraphDP:
    def __init__(self, driver_data=None, cfg=None):
        self.config = cfg
        self.grid_size = self.config['st_grid_size']
        self.alpha = 0.5

        # Kept for cost computation parity with MSA's ``reward_per_step``.
        self.reward_per_step = float(self.config['reward_per_step'])

        self.participants = [Participant(d) for d in driver_data]

        kx = int(np.log2(self.grid_size[0]))
        ky = int(np.log2(self.grid_size[1]))
        kt = int(np.log2(self.grid_size[2]))
        self.gran_params = [
            (2 ** i, 2 ** j, 2 ** t)
            for i, j, t in zip(range(1, kx + 1), range(1, ky + 1), range(1, kt + 1))
        ]

        self.total_budget = float(self.config['total_budget'])

        self.state = {
            'remain_budget': self.total_budget,
            'A': np.zeros(self.grid_size, dtype=int),
            'Q': 0.0,
            'E': 0.0,
            'obj': 0.0,
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def assignments(self):
        if 'random_seed' in self.config:
            np.random.seed(self.config['random_seed'])

        participant_num = len(self.participants)
        if participant_num == 0:
            return

        participant_ids = list(range(participant_num))

        while self.state['remain_budget'] > 0 and participant_ids:
            random_id = int(np.random.choice(participant_ids))
            participant = self.participants[random_id]

            if not self._is_valid(participant):
                participant_ids.remove(random_id)
                continue

            trial_state = copy.deepcopy(self.state)
            trial_state = self._task_design(participant, trial_state)

            if trial_state is None or trial_state['remain_budget'] < 0:
                participant.trajectories = []
                participant.reward = 0.0
                participant_ids.remove(random_id)
                continue

            self.state = trial_state
            participant_ids.remove(random_id)

        unassigned_ids = participant_ids
        assigned_ids = list(set(range(participant_num)) - set(unassigned_ids))
        self._participant_replacement(assigned_ids, unassigned_ids)

    def get_participant_trajectories(self):
        out = {}
        for p in self.participants:
            if p.trajectories:
                # Trajectories are already (x, y, t) sorted by t in design.
                out[p.id] = [(int(x), int(y), int(t)) for x, y, t in p.trajectories]
        return out

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _is_valid(self, participant):
        gx, gy, gt = self.grid_size
        ox, oy = participant.origin
        dx, dy = participant.destination
        if not (0 <= ox < gx and 0 <= oy < gy):
            return False
        if not (0 <= dx < gx and 0 <= dy < gy):
            return False
        if not (0 <= participant.start_time < gt and 0 <= participant.end_time < gt):
            return False
        if participant.end_time < participant.start_time:
            return False
        if participant.speed <= 0:
            return False
        # Mirror the project-wide sampler/MSA feasibility check: a trip is
        # admissible if the participant could travel from origin to
        # destination given the nominal ``speed`` (cells/interval). When this
        # holds but ``manhattan > avail`` we still accept the participant and
        # let the DP produce a best-effort path (path may end short of the
        # destination), matching how MSA and MSAGI handle such trips.
        manhattan = abs(ox - dx) + abs(oy - dy)
        avail = participant.end_time - participant.start_time
        if avail < math.ceil(manhattan / participant.speed):
            return False
        return True

    def _expected_cost(self, participant):
        """Cost identical to MSA's ``estimate_worker_cost`` (slack * unit cost)."""
        manhattan = (
            abs(participant.destination[0] - participant.origin[0])
            + abs(participant.destination[1] - participant.origin[1])
        )
        min_travel = manhattan / participant.speed
        avail = participant.end_time - participant.start_time
        slack = max(0.0, avail - min_travel)
        return slack * self.reward_per_step

    def _task_design(self, participant, t_state):
        cost = self._expected_cost(participant)
        if cost > t_state['remain_budget']:
            return None

        candidates = select_candidate_positions(participant, self.grid_size)
        if not candidates:
            return None

        nodes, edges, src, sink_layer, dst = construct_location_graph(
            participant, candidates, t_state['A'], self.gran_params, self.alpha
        )
        path_idx, _best_val = compute_best_path(nodes, edges, src, sink_layer, dst)
        if not path_idx:
            return None

        trajectory = [
            (nodes[i]['loc'][0], nodes[i]['loc'][1], nodes[i]['t']) for i in path_idx
        ]

        # Persist trajectory on the participant and update the coverage tensor
        # using the *full* path (transit cells included), matching MSA semantics.
        participant.trajectories = trajectory
        t_state['A'], t_state['Q'], t_state['E'], t_state['obj'] = update_global_data(
            t_state['A'], trajectory, self.gran_params, self.alpha
        )

        participant.reward = cost
        t_state['remain_budget'] -= cost
        return t_state

    def _participant_replacement(self, assigned_ids, unassigned_ids, max_attempts=10):
        attempts = 0
        while attempts < max_attempts:
            attempts += 1
            if not assigned_ids or not unassigned_ids:
                break

            assigned_id = int(np.random.choice(assigned_ids))
            unassigned_id = int(np.random.choice(unassigned_ids))
            assigned_p = self.participants[assigned_id]
            unassigned_p = self.participants[unassigned_id]

            trial_state = copy.deepcopy(self.state)
            for x, y, t in assigned_p.trajectories:
                trial_state['A'][int(x), int(y), int(t)] -= 1
            trial_state['remain_budget'] += assigned_p.reward
            Q, E, obj = compute_hierarchical_entropy(
                trial_state['A'], self.gran_params, self.alpha
            )
            trial_state['Q'], trial_state['E'], trial_state['obj'] = Q, E, obj

            new_state = self._task_design(unassigned_p, trial_state)
            if new_state is None or new_state['remain_budget'] < 0:
                unassigned_p.trajectories = []
                unassigned_p.reward = 0.0
                continue

            if (
                new_state['obj'] > self.state['obj']
                and unassigned_p.reward <= assigned_p.reward
            ):
                self.state = new_state
                assigned_p.trajectories = []
                assigned_p.reward = 0.0
                assigned_ids.remove(assigned_id)
                unassigned_ids.remove(unassigned_id)
                assigned_ids.append(unassigned_id)
            else:
                unassigned_p.trajectories = []
                unassigned_p.reward = 0.0


def get_graphdp_baseline_solution(task_settings, worker_infos, **kwargs):
    method = GraphDP(driver_data=worker_infos, cfg=task_settings)
    method.assignments()

    trajectories = method.get_participant_trajectories()
    selected_workers = list(trajectories.keys())
    cost = method.total_budget - method.state['remain_budget']

    return {
        'selected_workers': selected_workers,
        'worker_paths': trajectories,
        'total_cost': cost,
        'covered_count': method.state['Q'],
        'entropy': round(method.state['E'], 3),
        'objective': round(method.state['obj'], 3),
    }
