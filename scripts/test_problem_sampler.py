"""
Test script for ProblemSampler across all 5 datasets.

Usage:
  # Test all datasets (small, test mode, 1 problem each)
  python test/test_problem_sampler.py

  # Test specific dataset
  python test/test_problem_sampler.py --dataset citibike_nyc

  # Test with specific size and mode
  python test/test_problem_sampler.py --size medium --mode validation --problem-num 5

  # Force regeneration (ignore cached problem sets)
  python test/test_problem_sampler.py --regenerate

  # Test all sizes for all datasets
  python test/test_problem_sampler.py --all-sizes
"""

import os
import sys
import json
import argparse
import logging
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import DATASETS
from src.problem_sampler import ProblemSampler


ALL_DATASETS = ["T-Drive", "Grab-Posisi", "citibike_nyc", "divvy_chicago", "london_bikes"]
ALL_SIZES = ["small", "medium", "large", "huge"]


def setup_logger():
    logger = logging.getLogger("test_sampler")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        logger.addHandler(handler)
    return logger


def build_problem_cfg(ds_name, size, mode, problem_num, regenerate):
    ds = DATASETS[ds_name]
    scale = ds["problem_scales"][size]
    return {
        "mode": mode,
        "test_problem_id": 0,
        "problem_size": size,
        "problem_num": problem_num,
        "regenerate_problems": regenerate,
        "data_root_path": ds["data_root_path"],
        "dataset_path": ds["dataset_path"],
        "roi_range": ds["roi_range"],
        "date": ds["date"],
        "time_period": scale["time_period"],
        "time_interval": ds["time_interval"],
        "st_grid_size": scale["st_grid_size"],
        "total_budget": scale["total_budget"],
        "worker_num": scale["worker_num"],
        "reward_per_step": scale["reward_per_step"],
        "travel_speed": scale["travel_speed"],
    }


def validate_problem(problem, ds_name, size):
    """Validate a single generated problem for correctness."""
    ds = DATASETS[ds_name]
    scale = ds["problem_scales"][size]
    errors = []

    ts = problem["task_settings"]
    workers = problem["worker_infos"]

    # Check worker count
    if len(workers) != scale["worker_num"]:
        errors.append(f"Expected {scale['worker_num']} workers, got {len(workers)}")

    # Check grid size matches
    if ts["st_grid_size"] != scale["st_grid_size"]:
        errors.append(f"Grid size mismatch: {ts['st_grid_size']} != {scale['st_grid_size']}")

    grid = ts["st_grid_size"]
    for wid, info in workers.items():
        origin, dest, t_dep, t_arr, speed = info

        # Origin/destination within grid bounds
        if not (0 <= origin[0] < grid[0] and 0 <= origin[1] < grid[1]):
            errors.append(f"Worker {wid}: origin {origin} out of grid {grid[:2]}")
        if not (0 <= dest[0] < grid[0] and 0 <= dest[1] < grid[1]):
            errors.append(f"Worker {wid}: dest {dest} out of grid {grid[:2]}")

        # Time indices within bounds
        if not (0 <= t_dep < grid[2]):
            errors.append(f"Worker {wid}: t_dep={t_dep} out of range [0, {grid[2]})")
        if not (0 <= t_arr < grid[2]):
            errors.append(f"Worker {wid}: t_arr={t_arr} out of range [0, {grid[2]})")

        # Duration check
        if t_arr - t_dep < 2:
            errors.append(f"Worker {wid}: duration {t_arr - t_dep} < 2")

        # Origin != destination
        if origin == dest:
            errors.append(f"Worker {wid}: origin == destination {origin}")

        # Min travel time check
        manhattan = abs(origin[0] - dest[0]) + abs(origin[1] - dest[1])
        if (t_arr - t_dep) < manhattan / speed:
            errors.append(f"Worker {wid}: insufficient time for manhattan distance")

    return errors


def test_dataset(ds_name, size, mode, problem_num, regenerate, logger):
    """Test problem sampling for a single dataset+size combination."""
    ds = DATASETS[ds_name]
    scale = ds["problem_scales"][size]

    cfg = build_problem_cfg(ds_name, size, mode, problem_num, regenerate)

    t0 = time.time()
    sampler = ProblemSampler(problem_config=cfg, logger=logger)
    problems = sampler.sample_problems()
    elapsed = time.time() - t0

    expected = 1 if mode == "test" else problem_num
    success = len(problems) >= expected

    # Validate each problem
    all_errors = []
    for i, p in enumerate(problems):
        errs = validate_problem(p, ds_name, size)
        if errs:
            all_errors.extend([f"Problem #{i}: {e}" for e in errs])

    # Check problem sets file was saved correctly
    problem_sets_path = os.path.join(
        ds["data_root_path"], "problem_sets", f"{size}_{mode}.jsonl"
    )
    file_exists = os.path.exists(problem_sets_path)
    if file_exists:
        with open(problem_sets_path, "r") as f:
            saved_count = sum(1 for line in f if line.strip())
    else:
        saved_count = 0

    return {
        "dataset": ds_name,
        "size": size,
        "mode": mode,
        "expected": expected,
        "generated": len(problems),
        "success": success and not all_errors,
        "errors": all_errors,
        "elapsed": elapsed,
        "file_saved": file_exists,
        "file_count": saved_count,
        "worker_num": scale["worker_num"],
        "sample_date": problems[0]["task_settings"]["date"] if problems else None,
        "sample_time": problems[0]["task_settings"]["task_time_range"] if problems else None,
    }


def print_result(r):
    status = "PASS" if r["success"] else "FAIL"
    print(f"  [{status}] {r['dataset']:16s} {r['size']:8s} | "
          f"{r['generated']}/{r['expected']} problems, "
          f"{r['worker_num']} workers/prob, "
          f"{r['elapsed']:.1f}s")
    if r["sample_date"]:
        print(f"         date={r['sample_date']}, time={r['sample_time']}")
    if r["file_saved"]:
        print(f"         saved to problem_sets/{r['size']}_{r['mode']}.jsonl ({r['file_count']} entries)")
    if r["errors"]:
        for e in r["errors"][:5]:
            print(f"         ERROR: {e}")
        if len(r["errors"]) > 5:
            print(f"         ... and {len(r['errors']) - 5} more errors")


def main():
    parser = argparse.ArgumentParser(description="Test ProblemSampler for all datasets")
    parser.add_argument("--dataset", type=str, choices=ALL_DATASETS,
                        help="Test a specific dataset (default: all)")
    parser.add_argument("--size", type=str, default="small", choices=ALL_SIZES + ["huge"],
                        help="Problem size (default: small)")
    parser.add_argument("--mode", type=str, default="validation", choices=["test", "validation"],
                        help="Sampling mode (default: test)")
    parser.add_argument("--problem-num", type=int, default=20,
                        help="Number of problems to generate (default: 20)")
    parser.add_argument("--regenerate", action="store_true",
                        help="Force regeneration, ignoring cached problem sets")
    parser.add_argument("--all-sizes", action="store_true",
                        help="Test all sizes (small, medium, large) for each dataset")
    args = parser.parse_args()

    logger = setup_logger()

    datasets = [args.dataset] if args.dataset else ALL_DATASETS
    sizes = ALL_SIZES if args.all_sizes else [args.size]

    print("=" * 70)
    print("ProblemSampler Test")
    print(f"Datasets: {datasets}")
    print(f"Sizes: {sizes}")
    print(f"Mode: {args.mode}, Problems: {args.problem_num}")
    print("=" * 70)

    results = []
    for ds_name in datasets:
        for size in sizes:
            print(f"\n--- {ds_name} / {size} ---")
            r = test_dataset(ds_name, size, args.mode, args.problem_num, args.regenerate, logger)
            results.append(r)
            print_result(r)

    # Summary
    passed = sum(1 for r in results if r["success"])
    total = len(results)
    print("\n" + "=" * 70)
    print(f"SUMMARY: {passed}/{total} passed")
    for r in results:
        status = "PASS" if r["success"] else "FAIL"
        print(f"  [{status}] {r['dataset']:16s} {r['size']:8s} — "
              f"{r['generated']}/{r['expected']} problems in {r['elapsed']:.1f}s")
    print("=" * 70)

    if passed < total:
        sys.exit(1)


if __name__ == "__main__":
    main()
