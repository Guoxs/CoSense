import math
import numpy as np


def safe_log2(x):
    return 0.0 if x == 0 else math.log2(x)


def compute_objective(Q, E, alpha):
    return alpha * E + (1 - alpha) * (safe_log2(Q) if Q > 0 else 0)


def compute_hierarchical_entropy(A, gran_params, alpha=0.5):
    """
    Compute hierarchical entropy E(A) and global total Q.

    A             : 3D numpy array of shape (R, C, T)
    gran_params   : list of (Ik, Jk, Tk) for k = 1..kmax
    alpha         : tradeoff weight in [0,1] between balance and amount
    Returns (Q, E_hier, obj)
    """
    R, C, T_full = A.shape
    Q = float(A.sum())
    if Q == 0:
        return 0.0, 0.0, 0.0

    kmax = len(gran_params)
    max_logs = []
    for (Ik, Jk, Tk) in gran_params:
        max_logs.append(safe_log2(Ik * Jk * Tk))
    base_max = max_logs[0]

    E_sum = 0.0
    for idx, (Ik, Jk, Tk) in enumerate(gran_params):
        fr = R // Ik
        fc = C // Jk
        ft = T_full // Tk

        A_k = A.reshape(Ik, fr, Jk, fc, Tk, ft).sum(axis=(1, 3, 5))
        p = A_k / Q

        mask = (p > 0)
        p_nonzero = p[mask]
        E_k = -float((p_nonzero * np.log2(p_nonzero)).sum())
        w_k = (base_max / max_logs[idx]) if (max_logs[idx] > 0) else 0.0
        E_sum += w_k * E_k

    E_hier = E_sum / kmax
    obj = compute_objective(Q, E_hier, alpha)

    return Q, E_hier, obj


def update_global_data(A, trajectory, gran_params, alpha):
    """Update the global coverage tensor with a participant's full trajectory.

    ``trajectory`` is a list of ``(x, y, t_interval)`` triples (one per
    consecutive interval). Every visited cell -- including transit cells, not
    just sensing waypoints -- contributes to coverage.
    """
    for x, y, t_idx in trajectory:
        A[int(x), int(y), int(t_idx)] += 1
    Q, E_hier, obj = compute_hierarchical_entropy(A, gran_params, alpha)
    return A, Q, E_hier, obj


def compute_coverage_gain(loc, t_index, A, gran_params, alpha):
    Q_old, E_old, old_obj = compute_hierarchical_entropy(A, gran_params, alpha)
    A_copy = A.copy()
    A_copy[loc[0], loc[1], t_index] += 1
    Q_new, E_new, new_obj = compute_hierarchical_entropy(A_copy, gran_params, alpha)
    return new_obj - old_obj


def compute_coverage_gain_batch(positions, t_index, A, gran_params, alpha):
    """Vectorised marginal coverage gain for many ``(loc, t_index)`` pairs.

    Computes ``phi(A + A_{(l, t)}) - phi(A)`` (Eq. 7 of the paper) for each
    location in ``positions`` -- all at the same time interval -- using the
    O(1) update formula from Appendix 1 of the paper. This is dramatically
    faster than calling ``compute_coverage_gain`` per location because the
    expensive ``compute_hierarchical_entropy`` is invoked only once for the
    baseline ``A``.
    """
    if not positions:
        return []

    R, C, T_full = A.shape
    Q_old = float(A.sum())
    kmax = len(gran_params)
    if kmax == 0:
        return [0.0 for _ in positions]

    max_logs = [safe_log2(Ik * Jk * Tk) for (Ik, Jk, Tk) in gran_params]
    base_max = max_logs[0]
    weights = [
        (base_max / mk) if mk > 0 else 0.0 for mk in max_logs
    ]

    # Baseline aggregates per granularity (vectorised once).
    base_aggregates = []
    base_entropies = []
    for (Ik, Jk, Tk) in gran_params:
        fr, fc, ft = R // Ik, C // Jk, T_full // Tk
        A_k = A.reshape(Ik, fr, Jk, fc, Tk, ft).sum(axis=(1, 3, 5))
        base_aggregates.append(A_k)
        if Q_old > 0:
            p = A_k / Q_old
            mask = p > 0
            E_k = -float((p[mask] * np.log2(p[mask])).sum())
        else:
            E_k = 0.0
        base_entropies.append(E_k)

    # Baseline objective.
    if Q_old > 0:
        E_old = sum(w * Ek for w, Ek in zip(weights, base_entropies)) / kmax
        obj_old = compute_objective(Q_old, E_old, alpha)
    else:
        obj_old = 0.0

    gains = []
    Q_new = Q_old + 1.0
    log2_Q_new = math.log2(Q_new) if Q_new > 0 else 0.0
    log2_Q_old = math.log2(Q_old) if Q_old > 0 else 0.0

    for loc in positions:
        i0, j0 = int(loc[0]), int(loc[1])
        # Hierarchical entropy of the perturbed tensor reusing baseline state.
        E_new_total = 0.0
        for idx, (Ik, Jk, Tk) in enumerate(gran_params):
            fr, fc, ft = R // Ik, C // Jk, T_full // Tk
            ik = i0 // fr
            jk = j0 // fc
            tk = int(t_index) // ft

            A_k = base_aggregates[idx]
            old_cell = float(A_k[ik, jk, tk])
            new_cell = old_cell + 1.0

            # Closed-form update: from Appendix 1 of the paper.
            if Q_old > 0:
                sum_terms_old = Q_old * (log2_Q_old - base_entropies[idx])
            else:
                sum_terms_old = 0.0
            old_cell_term = old_cell * math.log2(old_cell) if old_cell > 0 else 0.0
            sum_terms_other = sum_terms_old - old_cell_term
            new_cell_term = new_cell * math.log2(new_cell) if new_cell > 0 else 0.0

            E_k_new = log2_Q_new - (sum_terms_other + new_cell_term) / Q_new
            E_new_total += weights[idx] * E_k_new

        E_new = E_new_total / kmax
        obj_new = compute_objective(Q_new, E_new, alpha)
        gains.append(obj_new - obj_old)

    return gains
