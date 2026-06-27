import math
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Iterable, Optional


def _normalize_dist(d: Dict[str, float], keys: Iterable[str], eps: float = 1e-9) -> np.ndarray:
    vec = np.array([float(d.get(k, 0.0)) for k in keys], dtype=float)
    vec = np.maximum(vec, 0.0)
    s = vec.sum()
    if s <= 0:
        vec = np.ones(len(vec), dtype=float)
        s = vec.sum()
    vec = (vec / s) + eps
    vec = vec / vec.sum()
    return vec


def _kl_divergence(p: np.ndarray, q: np.ndarray, base: float = 2.0) -> float:
    log = np.log(p / q)
    if base != math.e:
        log = log / math.log(base)
    return float(np.sum(p * log))


def _js_divergence(p: np.ndarray, q: np.ndarray, base: float = 2.0) -> float:
    m = 0.5 * (p + q)
    return 0.5 * _kl_divergence(p, m, base=base) + 0.5 * _kl_divergence(q, m, base=base)


def cellwise_preference_match(
    dict_grid: pd.DataFrame,
    path: List[Tuple[int, int, int]],
    preferences: Dict[str, float],
    keys: Optional[List[str]] = None,
    method: str = "kl",
    eps: float = 1e-9,
    apply_crime_penalty: bool = True,
) -> float:
    if len(path) == 0:
        return 0.0

    if keys is None:
        keys = sorted(preferences.keys())

    q = _normalize_dist(preferences, keys, eps=eps)
    scores = []

    for (r, c, t) in path:
        cell = dict_grid.at[r, c]
        if not isinstance(cell, dict):
            continue

        p = _normalize_dist(cell, keys, eps=eps)

        if method.lower() == "js":
            jsd = _js_divergence(p, q, base=2.0)
            s = 1.0 - jsd
        elif method.lower() == "kl":
            kl = _kl_divergence(p, q, base=math.e)
            s = math.exp(-kl)
        else:
            raise ValueError("Unsupported method. Use 'js' or 'kl'.")

        if apply_crime_penalty:
            crime_rate = cell.get('crime_rate', 0.0)
            s -= crime_rate * 0.5

        scores.append(max(0.0, min(1.0, s)))

    if len(scores) == 0:
        return 0.0
    return float(np.mean(scores))


def batch_worker_match_scores(
    dict_grid: pd.DataFrame,
    worker_paths: Dict[str, List[Tuple[int, int, int]]],
    worker_prefs: Dict[str, Dict[str, float]],
    keys: Optional[List[str]] = None,
    method: str = "js",
    apply_crime_penalty: bool = True,
) -> Dict[str, float]:
    results = {}
    for wid, path in worker_paths.items():
        prefs = worker_prefs[wid]['preferences']
        score = cellwise_preference_match(
            dict_grid, path, prefs, keys=keys, method=method,
            apply_crime_penalty=apply_crime_penalty,
        )
        results[wid] = score
    return results
