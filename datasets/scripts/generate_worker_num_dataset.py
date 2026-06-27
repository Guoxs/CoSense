#!/usr/bin/env python3
"""
Generate T-Drive medium worker_num sweep problem sets.

Fixed medium settings (16x16x16 grid, 240min window, total_budget=60, etc.),
vary worker_num in WORKER_NUM_SWEEP. Each worker_num gets the same 10 base
time windows; workers are nested subsets (w10 ⊂ w20 ⊂ ... ⊂ w100) so
performance differences reflect pool size, not different scenarios.

Outputs (per worker_num W):
  datasets/T-Drive/problem_sets/medium_w{W}_validation.jsonl

Also writes:
  datasets/T-Drive/problem_sets/worker_num_sweep_manifest.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.config import DATASETS, WORKER_NUM_SWEEP
from src.problem_sampler import ProblemSampler


def _setup_logger() -> logging.Logger:
    logger = logging.getLogger("generate_worker_num_dataset")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        logger.addHandler(handler)
    return logger


def _build_sampler_cfg(
    *,
    dataset_name: str,
    max_worker_num: int,
    problem_num: int,
    seed: int,
) -> dict:
    ds = DATASETS[dataset_name]
    scale = ds["problem_scales"]["medium"]
    return {
        "mode": "validation",
        "test_problem_id": 0,
        "problem_size": "medium",
        "problem_num": problem_num,
        "regenerate_problems": True,
        "data_root_path": ds["data_root_path"],
        "dataset_path": ds["dataset_path"],
        "roi_range": ds["roi_range"],
        "date": ds["date"],
        "time_period": scale["time_period"],
        "time_interval": ds["time_interval"],
        "st_grid_size": scale["st_grid_size"],
        "total_budget": 60.0,
        "worker_num": max_worker_num,
        "reward_per_step": scale["reward_per_step"],
        "travel_speed": scale["travel_speed"],
        "random_seed": seed,
    }


def _collect_valid_workers(
    sampler: ProblemSampler,
    task_settings: dict,
) -> list[tuple[str, list]]:
    """Return all valid (trip_id, worker_info) pairs for a time window, sorted by trip_id."""
    date = task_settings["date"]
    window_start = pd.to_datetime(f"{date} {task_settings['task_time_range'][0]}")
    window_end = pd.to_datetime(f"{date} {task_settings['task_time_range'][1]}")

    df = sampler.raw_data
    trips = df[
        (df["date_str"] == date)
        & (df["start_time"] >= window_start)
        & (df["end_time"] <= window_end)
    ]
    if trips.empty:
        return []

    roi = sampler.cfg["roi_range"]
    grid_size = task_settings["st_grid_size"]
    time_interval = sampler.cfg["time_interval"]
    travel_speed = task_settings["travel_speed"]

    s_lat = trips["start_lat"].values
    s_lng = trips["start_lng"].values
    e_lat = trips["end_lat"].values
    e_lng = trips["end_lng"].values

    lat_min, lat_max, lon_min, lon_max = roi
    lat_step = (lat_max - lat_min) / grid_size[0]
    lng_step = (lon_max - lon_min) / grid_size[1]

    s_r = np.clip(((s_lat - lat_min) / lat_step).astype(int), 0, grid_size[0] - 1)
    s_c = np.clip(((s_lng - lon_min) / lng_step).astype(int), 0, grid_size[1] - 1)
    e_r = np.clip(((e_lat - lat_min) / lat_step).astype(int), 0, grid_size[0] - 1)
    e_c = np.clip(((e_lng - lon_min) / lng_step).astype(int), 0, grid_size[1] - 1)

    dep_min = (trips["start_time"] - window_start).dt.total_seconds().values / 60.0
    arr_min = (trips["end_time"] - window_start).dt.total_seconds().values / 60.0
    t_dep = (dep_min / time_interval).astype(int)
    t_arr = (arr_min / time_interval).astype(int)

    diff_cell = (s_r != e_r) | (s_c != e_c)
    dep_ok = (t_dep >= 0) & (t_dep < grid_size[2])
    arr_ok = (t_arr >= 0) & (t_arr < grid_size[2])
    duration_ok = (t_arr - t_dep) >= 2
    manhattan = (np.abs(s_r - e_r) + np.abs(s_c - e_c)).astype(float) / travel_speed
    speed_ok = (t_arr - t_dep) >= manhattan

    valid = diff_cell & dep_ok & arr_ok & duration_ok & speed_ok
    valid_idx = np.where(valid)[0]
    trip_ids = trips["trip_id"].values

    workers: list[tuple[str, list]] = []
    for i in valid_idx:
        wid = str(trip_ids[i])
        workers.append(
            (
                wid,
                [
                    (int(s_r[i]), int(s_c[i])),
                    (int(e_r[i]), int(e_c[i])),
                    int(t_dep[i]),
                    int(t_arr[i]),
                    float(travel_speed),
                ],
            )
        )
    workers.sort(key=lambda x: x[0])
    return workers


def _sample_base_windows(
    sampler: ProblemSampler,
    *,
    problem_num: int,
    max_worker_num: int,
    seed: int,
) -> list[dict]:
    """Find problem_num time windows each with >= max_worker_num valid workers."""
    random.seed(seed)
    np.random.seed(seed)

    available_dates = sampler._get_available_dates()
    viable = sampler._find_viable_windows(available_dates)
    viable = [(d, m, n) for d, m, n in viable if n >= max_worker_num]
    if not viable:
        raise RuntimeError(
            f"No time window with >= {max_worker_num} valid workers found. "
            "Try lowering max_worker_num or check dataset."
        )

    time_period = sampler.cfg["time_period"]
    time_interval = sampler.cfg["time_interval"]
    scale = DATASETS[sampler.cfg.get("dataset_name", "T-Drive")]["problem_scales"]["medium"]

    random.shuffle(viable)
    base_problems: list[dict] = []
    idx = 0
    max_retries = problem_num * 20
    attempts = 0

    while len(base_problems) < problem_num and attempts < max_retries:
        attempts += 1
        date, base_start_min, _ = viable[idx % len(viable)]
        idx += 1

        jitter = random.randint(-time_interval, time_interval)
        start_minute = max(0, min(24 * 60 - time_period - 1, base_start_min + jitter))
        end_minute = start_minute + time_period
        task_time_range = [
            f"{start_minute // 60:02d}:{start_minute % 60:02d}:00",
            f"{end_minute // 60:02d}:{end_minute % 60:02d}:00",
        ]

        task_settings = {
            "date": date,
            "task_time_range": task_time_range,
            "st_grid_size": list(sampler.cfg["st_grid_size"]),
            "total_budget": 60.0,
            "worker_num": max_worker_num,
            "time_period": int(time_period),
            "time_interval": int(time_interval),
            "reward_per_step": float(scale["reward_per_step"]),
            "travel_speed": float(scale["travel_speed"]),
        }

        workers = _collect_valid_workers(sampler, task_settings)
        if len(workers) < max_worker_num:
            continue

        base_problems.append(
            {
                "task_settings": task_settings,
                "workers": workers[:max_worker_num],
            }
        )

    if len(base_problems) < problem_num:
        raise RuntimeError(
            f"Only found {len(base_problems)}/{problem_num} windows with "
            f">= {max_worker_num} workers after {attempts} attempts."
        )

    return base_problems


def _write_problem_sets(
    *,
    out_dir: Path,
    base_problems: list[dict],
    worker_nums: list[int],
    mode: str,
) -> dict:
    manifest = {
        "dataset": "T-Drive",
        "base_scale": "medium",
        "total_budget": 60.0,
        "problem_num_per_worker_num": len(base_problems),
        "worker_nums": worker_nums,
        "mode": mode,
        "files": {},
        "base_windows": [
            {
                "index": i,
                "date": bp["task_settings"]["date"],
                "task_time_range": bp["task_settings"]["task_time_range"],
                "max_workers_available": len(bp["workers"]),
            }
            for i, bp in enumerate(base_problems)
        ],
    }

    out_dir.mkdir(parents=True, exist_ok=True)

    for w in worker_nums:
        size_key = f"medium_w{w}"
        out_path = out_dir / f"{size_key}_{mode}.jsonl"
        problems = []
        for bp in base_problems:
            ts = dict(bp["task_settings"])
            ts["worker_num"] = w
            ts["total_budget"] = 60.0
            worker_infos = {wid: info for wid, info in bp["workers"][:w]}
            problems.append({"task_settings": ts, "worker_infos": worker_infos})

        with open(out_path, "w") as f:
            for p in problems:
                f.write(json.dumps(p) + "\n")

        manifest["files"][str(w)] = str(out_path)
        print(f"  wrote {out_path} ({len(problems)} problems, {w} workers each)")

    manifest_path = out_dir / "worker_num_sweep_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"  wrote {manifest_path}")

    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate T-Drive medium worker_num sweep problem sets."
    )
    parser.add_argument("--dataset", type=str, default="T-Drive")
    parser.add_argument("--problem-num", type=int, default=10)
    parser.add_argument(
        "--worker-nums",
        type=str,
        default=",".join(str(w) for w in WORKER_NUM_SWEEP),
        help=f"Comma-separated worker counts (default: {WORKER_NUM_SWEEP})",
    )
    parser.add_argument("--max-worker-num", type=int, default=None,
                        help="Pool size per window (default: max of --worker-nums)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--mode", type=str, default="validation",
                        choices=["validation", "test"])
    parser.add_argument(
        "--output-subdir",
        type=str,
        default="problem_sets",
        help="Subdir under datasets/{dataset}/ for JSONL output",
    )
    args = parser.parse_args()

    if args.dataset not in DATASETS:
        raise SystemExit(f"Unknown dataset: {args.dataset}")

    worker_nums = sorted({int(x.strip()) for x in args.worker_nums.split(",") if x.strip()})
    if not worker_nums:
        raise SystemExit("No worker_nums specified.")

    max_worker_num = args.max_worker_num or max(worker_nums)
    if max_worker_num < max(worker_nums):
        raise SystemExit(
            f"--max-worker-num ({max_worker_num}) must be >= max worker_nums ({max(worker_nums)})"
        )

    logger = _setup_logger()
    ds = DATASETS[args.dataset]
    out_dir = Path(ds["data_root_path"]) / args.output_subdir

    print("=" * 72)
    print(f"Dataset: {args.dataset}")
    print(f"Base scale: medium (fixed grid/time/budget)")
    print(f"Worker nums: {worker_nums}")
    print(f"Problems per worker_num: {args.problem_num}")
    print(f"Max pool per window: {max_worker_num}")
    print(f"Output: {out_dir}")
    print("=" * 72)

    cfg = _build_sampler_cfg(
        dataset_name=args.dataset,
        max_worker_num=max_worker_num,
        problem_num=args.problem_num,
        seed=args.seed,
    )
    cfg["dataset_name"] = args.dataset
    sampler = ProblemSampler(problem_config=cfg, logger=logger)
    sampler.raw_data = sampler._load_data()

    print(f"\nFinding {args.problem_num} base windows (>= {max_worker_num} workers each)...")
    base_problems = _sample_base_windows(
        sampler,
        problem_num=args.problem_num,
        max_worker_num=max_worker_num,
        seed=args.seed,
    )

    print(f"\nWriting problem sets for {len(worker_nums)} worker_num values...")
    manifest = _write_problem_sets(
        out_dir=out_dir,
        base_problems=base_problems,
        worker_nums=worker_nums,
        mode=args.mode,
    )

    total = len(worker_nums) * args.problem_num
    print(f"\nDone. {total} problems across {len(worker_nums)} worker_num settings.")
    print(f"Manifest: {out_dir / 'worker_num_sweep_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
