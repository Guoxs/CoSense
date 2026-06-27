"""Cache expensive region-partition / grid-mapping intermediates for plotting."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from scripts.region_partition import (
    PartitionConfig,
    apply_region_clustering,
    get_interior_region_ids,
    prepare_cluster_display_labels,
    region_partition,
)


def _stable_hash(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _roadmap_mtime(road_path: Optional[Path]) -> float:
    if road_path is None or not Path(road_path).exists():
        return 0.0
    return float(Path(road_path).stat().st_mtime)


def partition_fingerprint(
    dataset_name: str,
    config: PartitionConfig,
    *,
    road_path: Optional[Path] = None,
) -> str:
    return _stable_hash(
        {
            "dataset": dataset_name,
            "road_mtime": _roadmap_mtime(road_path),
            "grid_size": tuple(config.grid_size),
            "dilation_radius": config.dilation_radius,
            "min_region_cells": config.min_region_cells,
            "connectivity": config.connectivity,
        }
    )


def mapping_fingerprint(
    partition_fp: str,
    *,
    n_region_clusters: Optional[int],
    closing_radius: int,
    problem_size: str,
    grid_xy: Sequence[int],
) -> str:
    return _stable_hash(
        {
            "partition_fp": partition_fp,
            "n_region_clusters": n_region_clusters,
            "closing_radius": closing_radius,
            "problem_size": problem_size,
            "grid_xy": tuple(int(x) for x in grid_xy),
        }
    )


def _partition_cache_path(cache_dir: Path, dataset_name: str, fp: str) -> Path:
    return cache_dir / "partition" / f"{dataset_name}_{fp}.npz"


def _mapping_cache_path(cache_dir: Path, dataset_name: str, fp: str) -> Path:
    return cache_dir / "mapping" / f"{dataset_name}_{fp}.npz"


def load_partition_cache(cache_path: Path) -> Optional[Dict[str, Any]]:
    if not cache_path.exists():
        return None
    data = np.load(cache_path, allow_pickle=False)
    return {
        "low_labels": data["low_labels"],
        "bounds": tuple(float(x) for x in data["bounds"].tolist()),
    }


def save_partition_cache(cache_path: Path, low_labels: np.ndarray, bounds: Sequence[float]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        low_labels=np.asarray(low_labels, dtype=np.int32),
        bounds=np.asarray(bounds, dtype=np.float64),
    )


def load_mapping_cache(cache_path: Path) -> Optional[Dict[str, Any]]:
    if not cache_path.exists():
        return None
    data = np.load(cache_path, allow_pickle=False)
    keys = data["region_grid_counts_keys"]
    vals = data["region_grid_counts_vals"]
    return {
        "labels": data["labels"],
        "display_labels": data["display_labels"],
        "interior_rids": set(int(x) for x in data["interior_rids"].tolist()),
        "grid_region_map": data["grid_region_map"],
        "region_grid_counts": {int(k): int(v) for k, v in zip(keys.tolist(), vals.tolist())},
    }


def save_mapping_cache(
    cache_path: Path,
    *,
    labels: np.ndarray,
    display_labels: np.ndarray,
    interior_rids,
    grid_region_map: np.ndarray,
    region_grid_counts: Dict[int, int],
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    keys = np.fromiter(region_grid_counts.keys(), dtype=np.int32)
    vals = np.fromiter(region_grid_counts.values(), dtype=np.int32)
    np.savez_compressed(
        cache_path,
        labels=np.asarray(labels, dtype=np.int32),
        display_labels=np.asarray(display_labels, dtype=np.int32),
        interior_rids=np.asarray(sorted(int(r) for r in interior_rids), dtype=np.int32),
        grid_region_map=np.asarray(grid_region_map, dtype=np.int32),
        region_grid_counts_keys=keys,
        region_grid_counts_vals=vals,
    )


def get_partition_result(
    dataset_name: str,
    roads,
    config: PartitionConfig,
    *,
    cache_dir: Path,
    use_cache: bool = True,
    road_path: Optional[Path] = None,
    force_recompute: bool = False,
) -> Tuple[Dict[str, Any], str]:
    """Load or compute low-level partition; returns (result_dict, fingerprint)."""
    fp = partition_fingerprint(dataset_name, config, road_path=road_path)
    cache_path = _partition_cache_path(cache_dir, dataset_name, fp)

    if use_cache and not force_recompute:
        cached = load_partition_cache(cache_path)
        if cached is not None:
            print(f"  [cache hit] partition -> {cache_path.name}")
            return cached, fp

    print(f"  [compute] region_partition -> cache {cache_path.name}")
    full = region_partition(roads, n_clusters=None, config=config)
    out = {"low_labels": full["low_labels"], "bounds": full["bounds"]}
    if use_cache:
        save_partition_cache(cache_path, out["low_labels"], out["bounds"])
    return out, fp


def get_city_mapping_assets(
    dataset_name: str,
    partition: Dict[str, Any],
    partition_fp: str,
    *,
    roi,
    grid_xy: Sequence[int],
    n_region_clusters: Optional[int],
    problem_size: str,
    build_grid_to_region_map,
    cache_dir: Path,
    use_cache: bool = True,
    closing_radius: int = 2,
    force_recompute: bool = False,
) -> Dict[str, Any]:
    """Load or compute clustered labels + grid mapping for plotting."""
    fp = mapping_fingerprint(
        partition_fp,
        n_region_clusters=n_region_clusters,
        closing_radius=closing_radius,
        problem_size=problem_size,
        grid_xy=grid_xy,
    )
    cache_path = _mapping_cache_path(cache_dir, dataset_name, fp)

    if use_cache and not force_recompute:
        cached = load_mapping_cache(cache_path)
        if cached is not None:
            print(f"  [cache hit] mapping -> {cache_path.name}")
            cached["bounds"] = partition["bounds"]
            cached["low_labels"] = partition["low_labels"]
            return cached

    print(f"  [compute] cluster/map -> cache {cache_path.name}")
    low_labels = partition["low_labels"]
    bounds = partition["bounds"]
    labels = apply_region_clustering(low_labels, n_region_clusters)
    interior_rids = get_interior_region_ids(labels)
    display_labels = prepare_cluster_display_labels(
        labels, n_region_clusters, closing_radius=closing_radius
    )
    grid_region_map = build_grid_to_region_map(labels, bounds, roi, grid_xy)
    region_grid_counts = {
        int(rid): int((grid_region_map == rid).sum()) for rid in interior_rids
    }

    assets = {
        "low_labels": low_labels,
        "bounds": bounds,
        "labels": labels,
        "display_labels": display_labels,
        "interior_rids": interior_rids,
        "grid_region_map": grid_region_map,
        "region_grid_counts": region_grid_counts,
    }
    if use_cache:
        save_mapping_cache(
            cache_path,
            labels=labels,
            display_labels=display_labels,
            interior_rids=interior_rids,
            grid_region_map=grid_region_map,
            region_grid_counts=region_grid_counts,
        )
    return assets
