"""Helpers for GraphDP location graph construction and DP path search.

Conventions (aligned with MSA/MSAGI and the rest of MAPUS):
- ``t`` is a *time-interval index*, NOT minutes.
- ``speed`` is grid cells per *interval* (used only for trip-level
  feasibility, mirroring ``problem_sampler``/MSA).
- The output trajectory advances by **one 4-neighbour step (or stay) per
  interval**, so consecutive positions differ by at most one cell in
  Manhattan distance.

The location graph follows "Urban Sensing Based on Human Mobility"
(Ji et al., UbiComp'16):
1. Location selection (Figure 5): for each interval ``t``, keep cells that
   are reachable from the origin by ``t`` and from which the destination can
   still be reached by ``t_end``. When the trip is physically infeasible at
   one cell per interval (``manhattan(O, D) > t_end - t_start``) we relax
   the "return to destination" budget by the unavoidable shortfall so that
   the DP can still produce a best-effort path -- this matches the
   permissive feasibility used by MSA/MSAGI elsewhere in MAPUS.
2. Location graph (Figure 8/9): one node per ``(loc, t)``; edges only
   between consecutive intervals and only when the move is 4-neighbour (or
   stay).
3. Path computing (Eq. 9): DP from ``(l_s, t_s)`` to the best node in the
   final layer (the destination when reachable; otherwise the closest
   reachable cell with the highest cumulative coverage).
"""

import numpy as np

from src.baselines.entropy import compute_coverage_gain_batch


def _participant_fields(participant):
    """Return (origin, destination, t_start, t_end, speed) for either a dict or
    a Participant object. Times are interpreted as *interval indices*."""
    if isinstance(participant, dict):
        ori = tuple(participant['origin'])
        dst = tuple(participant['destination'])
        t_start = int(participant['start_time'])
        t_end = int(participant['end_time'])
        speed = float(participant['speed'])
    else:
        ori = tuple(participant.origin)
        dst = tuple(participant.destination)
        t_start = int(participant.start_time)
        t_end = int(participant.end_time)
        speed = float(participant.speed)
    return ori, dst, t_start, t_end, speed


def select_candidate_positions(participant, grid_shape):
    """Return ``{t: [(i, j), ...]}`` -- feasible cells per interval.

    Movement is one 4-neighbour step (or stay) per interval. Reachability is
    therefore checked via Manhattan distance:

        manhattan(ori, (i, j)) <= (t - t_start)
        manhattan((i, j), dst) <= (t_end - t) + slack_deficit

    where ``slack_deficit = max(0, manhattan(ori, dst) - (t_end - t_start))``
    is the unavoidable shortfall when the participant physically cannot reach
    the destination at one cell per interval. Adding ``slack_deficit`` to the
    "return to destination" budget mimics the best-effort behaviour of MSA /
    MSAGI -- they too accept such workers and their paths end at whichever
    cell they can reach. With ``slack_deficit == 0`` this reduces to the
    strict paper-aligned filter.
    """
    rows, cols, t_num = grid_shape
    ori, dst, t_start, t_end, _speed = _participant_fields(participant)

    t_start = max(0, t_start)
    t_end = min(t_num - 1, t_end)
    if t_end < t_start:
        return {}

    avail = t_end - t_start
    od_dist = abs(ori[0] - dst[0]) + abs(ori[1] - dst[1])
    slack_deficit = max(0, od_dist - avail)

    I, J = np.meshgrid(np.arange(rows), np.arange(cols), indexing='ij')
    dist_to_ori = np.abs(I - ori[0]) + np.abs(J - ori[1])
    dist_to_dst = np.abs(I - dst[0]) + np.abs(J - dst[1])

    candidates = {}
    for t in range(t_start, t_end + 1):
        budget_to = t - t_start
        budget_from = (t_end - t) + slack_deficit
        mask = (dist_to_ori <= budget_to) & (dist_to_dst <= budget_from)
        if not mask.any():
            continue
        ii, jj = np.nonzero(mask)
        candidates[t] = list(zip(ii.tolist(), jj.tolist()))

    return candidates


def construct_location_graph(participant, candidates, A, gran_params, alpha):
    """Build the layered DAG described in the paper.

    Nodes are ``(loc, t)`` pairs annotated with the marginal coverage gain
    ``phi{(l, t) | A}`` (Eq. 7). Edges connect interval ``t`` to interval
    ``t + 1`` and respect the 4-neighbour-or-stay movement constraint.

    Returns ``(nodes, edges, source_idx, sink_idx)``:
      - ``nodes``: list of dicts ``{'loc', 't', 'cov'}`` sorted by ``t``.
      - ``edges``: dict ``{u: [v1, v2, ...]}`` for outgoing edges.
      - ``source_idx``: index of ``(origin, t_start)`` (unique in layer t_start
        because only the origin satisfies ``manhattan == 0``).
      - ``sink_idx``: index of ``(destination, t_end)`` (analogous).
    """
    ori, dst, t_start, t_end, _speed = _participant_fields(participant)

    nodes = []
    node_map = {}
    layer_nodes = {}

    for t in sorted(candidates.keys()):
        positions = candidates[t]
        if not positions:
            continue
        # Batch coverage-gain computation for this layer keeps O(layer_size)
        # entropy evaluations rather than O(layer_size * grid_volume).
        gains = compute_coverage_gain_batch(positions, t, A, gran_params, alpha)
        layer = []
        for loc, gain in zip(positions, gains):
            idx = len(nodes)
            nodes.append({'loc': tuple(loc), 't': t, 'cov': float(gain)})
            node_map[(tuple(loc), t)] = idx
            layer.append(idx)
        layer_nodes[t] = layer

    edges = {}
    for t, layer in layer_nodes.items():
        next_layer = layer_nodes.get(t + 1)
        if not next_layer:
            continue
        for u in layer:
            ux, uy = nodes[u]['loc']
            for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                key = ((ux + dx, uy + dy), t + 1)
                v = node_map.get(key)
                if v is not None:
                    edges.setdefault(u, []).append(v)

    source_idx = node_map.get((ori, t_start))

    # The sink layer is the last layer present in ``candidates``. When the
    # worker can physically reach the destination at one cell per interval the
    # destination is in this layer and will be chosen by the DP (its distance
    # to ``dst`` is zero). Otherwise the DP picks the closest reachable cell,
    # matching MSA/MSAGI's best-effort behaviour.
    sink_layer = layer_nodes.get(t_end, [])
    return nodes, edges, source_idx, sink_layer, dst


def compute_best_path(nodes, edges, source_idx, sink_layer, dst):
    """DP over the layered DAG (Algorithm in section "Path Computing").

    Maximises the sum of node coverage values along the path
    ``source -> ... -> sink``. The sink is selected among the nodes of the
    final layer: when the destination is reachable at one cell per interval
    it is in the sink layer and is the natural maximiser (its own marginal
    coverage gain is non-negative and zero shortfall is preferred). For
    physically infeasible trips the DP falls back to the reachable cell with
    the highest cumulative coverage, breaking ties by Manhattan distance to
    the destination so the path still ends as close to ``dst`` as possible.
    """
    if source_idx is None or not nodes or not sink_layer:
        return [], 0.0

    n = len(nodes)
    best_val = [-float('inf')] * n
    predecessor = [-1] * n
    best_val[source_idx] = nodes[source_idx]['cov']

    # Nodes are already in topological order because we appended them layer
    # by layer in increasing ``t`` order in ``construct_location_graph``.
    for u in range(n):
        val_u = best_val[u]
        if val_u == -float('inf'):
            continue
        for v in edges.get(u, ()):
            new_val = val_u + nodes[v]['cov']
            if new_val > best_val[v]:
                best_val[v] = new_val
                predecessor[v] = u

    # Pick the best sink node: maximise coverage, then minimise residual
    # Manhattan distance to ``dst`` to favour reaching the destination.
    best_sink = None
    best_key = None
    for v in sink_layer:
        if best_val[v] == -float('inf'):
            continue
        loc = nodes[v]['loc']
        residual = abs(loc[0] - dst[0]) + abs(loc[1] - dst[1])
        key = (best_val[v], -residual)
        if best_key is None or key > best_key:
            best_key = key
            best_sink = v

    if best_sink is None:
        return [], 0.0

    path = []
    u = best_sink
    while u != -1:
        path.append(u)
        u = predecessor[u]
    path.reverse()
    return path, best_val[best_sink]
