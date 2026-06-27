#!/usr/bin/env python3
"""
Baseline comparison script for MAPUS.

Compares baseline methods (RN, TVPG, TCPG, MSA, MSAGI, GraphDP, TradMAPUS, SingleLLM) across
multiple problems, including alignment score computation.

Usage:
  # Single dataset + size
  python baselines_comparison.py --dataset T-Drive --size small

  # All sizes for one dataset
  python baselines_comparison.py --dataset T-Drive --all-sizes

  # All datasets x all sizes
  python baselines_comparison.py --all

  # Custom methods
  python baselines_comparison.py --all --methods RN TVPG MSA MSAGI

  # Single LLM baseline
  python baselines_comparison.py --dataset T-Drive --size small --methods SingleLLM
"""

import os
import sys
import time
import json
import argparse
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import Config
from src.utils import setup_logger, get_land_attr_info
from src.core.profiles import generate_worker_profiles
from src.problem_sampler import ProblemSampler
from src.baselines.solver import get_baseline_solution
from src.core.alignment import batch_worker_match_scores


ALL_DATASETS = ["T-Drive", "Grab-Posisi", "citibike_nyc", "divvy_chicago", "london_bikes"]
ALL_SIZES = ["small", "medium", "large"] #, "huge"]


def _normalize_method_name(m: str) -> str:
    """Normalize method names from CLI/user input to canonical solver names."""
    if not isinstance(m, str):
        return m
    mm = m.strip()
    low = mm.lower().replace("-", "_").replace(" ", "")
    if low in {"singlellm", "single_llm"}:
        return "SingleLLM"
    if low in {"tradmapus", "trad_mapus", "trad-mapus", "cmapus"}:
        return "TradMAPUS"
    return mm


def _is_single_llm(m: str) -> bool:
    return _normalize_method_name(m) == "SingleLLM"


def _write_single_llm_batch_summary(
    output_dir: str,
    cfg: Config,
    problems: list,
    all_results: list,
    logger,
) -> None:
    """Write batch_summary.json for SingleLLM-only runs (under outputs/single_llm/...)."""
    per_problem = []
    for idx, results in enumerate(all_results):
        row: dict = {"problem_idx": idx}
        r = results.get("SingleLLM")
        if not r:
            row["error"] = "missing_method_result"
            per_problem.append(row)
            continue
        if "error" in r:
            row["error"] = r["error"]
            row["runtime"] = float(r.get("runtime", 0) or 0)
            per_problem.append(row)
            continue

        sol = r.get("solution") or {}
        lu = sol.get("llm_usage") or {}
        row.update(
            {
                "runtime": float(r.get("runtime", 0) or 0),
                "covered_count": int(sol.get("covered_count", 0) or 0),
                "entropy": float(sol.get("entropy", 0) or 0),
                "objective": float(sol.get("objective", 0) or 0),
                "alignment": float(sol.get("alignment", 0) or 0),
                "total_cost": float(sol.get("total_cost", 0) or 0),
                "num_selected_workers": len(sol.get("selected_workers") or []),
                "llm_input_tokens": int(lu.get("input_tokens", 0) or 0),
                "llm_output_tokens": int(lu.get("output_tokens", 0) or 0),
                "llm_total_tokens": int(lu.get("total_tokens", 0) or 0),
                "llm_api_calls": int(lu.get("api_calls", 0) or 0),
                "llm_usage": lu,
            }
        )
        per_problem.append(row)

    ok_rows = [p for p in per_problem if "error" not in p]
    n_ok = len(ok_rows)
    n_all = len(per_problem)

    def _mean(key: str) -> float:
        if not ok_rows:
            return 0.0
        return float(np.mean([float(p.get(key, 0) or 0) for p in ok_rows]))

    def _std(key: str) -> float:
        if len(ok_rows) < 2:
            return 0.0
        return float(np.std([float(p.get(key, 0) or 0) for p in ok_rows], ddof=0))

    numeric_keys = [
        "runtime",
        "covered_count",
        "entropy",
        "objective",
        "alignment",
        "total_cost",
        "num_selected_workers",
        "llm_input_tokens",
        "llm_output_tokens",
        "llm_total_tokens",
        "llm_api_calls",
    ]

    averages = {k: _mean(k) for k in numeric_keys}
    stds = {k: _std(k) for k in numeric_keys}

    payload = {
        "dataset": cfg.dataset_name,
        "problem_size": cfg.problem_size,
        "method": "SingleLLM",
        "num_problems": n_all,
        "num_successful_problems": n_ok,
        "per_problem": per_problem,
        "averages": averages,
        "std": stds,
    }

    summary_path = os.path.join(output_dir, "batch_summary.json")
    with open(summary_path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"batch_summary saved to {summary_path}")


def compare_single_problem(
    task_settings, worker_infos, methods,
    geo_attr_info, worker_profiles, problem_idx=0,
    single_llm_log_dir=None, llm_config=None,
    dataset_name: str = None,
):
    """Compare baseline methods on one problem, including alignment score.

    Args:
        task_settings: Task configuration
        worker_infos: Worker information dict
        methods: List of baseline methods to compare
        geo_attr_info: Geographic attributes DataFrame
        worker_profiles: Worker profiles dict
        problem_idx: Problem index for logging
        single_llm_log_dir: Log directory for SingleLLM (optional)
        llm_config: LLM configuration for SingleLLM (optional)
    """
    results = {}
    print(f"\n--- Problem {problem_idx + 1} ---")

    for method in methods:
        print(f"  {method}...", end=" ", flush=True)
        t0 = time.time()

        try:
            kwargs = {}
            if method in ['MSA', 'MSAGI']:
                kwargs = {'num_starts': 5, 'max_iterations': 100}
            elif method == 'SingleLLM':
                # Pass logging directory and geo attributes for SingleLLM
                if single_llm_log_dir:
                    kwargs['log_dir'] = single_llm_log_dir
                if geo_attr_info is not None and not geo_attr_info.empty:
                    kwargs['geo_attr_df'] = geo_attr_info
                # Also pass worker profiles for preference matching
                kwargs['worker_profiles'] = worker_profiles
                # Pass LLM configuration
                if llm_config:
                    kwargs['llm_config'] = llm_config
            elif method == 'TradMAPUS':
                if geo_attr_info is not None and not geo_attr_info.empty:
                    kwargs['geo_attr_df'] = geo_attr_info
                kwargs['worker_profiles'] = worker_profiles
                kwargs['algorithm_params'] = {
                    'selection_beta': 0.5,
                    'selection_epsilon': 1e-3,
                    'max_refine_iterations': 5,
                    'utility_lambda': 0.5,
                    'max_negotiation_rounds': 5,
                    'max_pair_attempts': 10,
                    'overlap_threshold': 1e-3,
                    'enable_fairness_selection': True,
                    'enable_negotiation': True,
                }

            solution = get_baseline_solution(task_settings, worker_infos, method, **kwargs)
            runtime = time.time() - t0

            # Compute alignment score (preference-path matching via JSD)
            alignment = 0.0
            if solution and solution.get('worker_paths') and geo_attr_info is not None and not geo_attr_info.empty:
                try:
                    apply_crime_penalty = dataset_name != 'Grab-Posisi'
                    scores = batch_worker_match_scores(
                        geo_attr_info,
                        solution['worker_paths'],
                        worker_profiles,
                        apply_crime_penalty=apply_crime_penalty,
                    )
                    alignment = sum(scores.values()) / len(scores) if scores else 0.0
                except Exception as e:
                    print(f"(alignment err: {e})", end=" ")

            solution['alignment'] = round(alignment, 4)

            results[method] = {'solution': solution, 'runtime': runtime}
            print(f"ok {runtime:.2f}s")

        except Exception as e:
            print(f"FAIL: {e}")
            results[method] = {'error': str(e), 'runtime': 0}

    return results


def run_comparison(cfg: Config, methods: list, append_mode: bool = False):
    """Run baseline comparison across all problems for one dataset+size.

    Args:
        cfg: Config object
        methods: List of baseline methods to run
        append_mode: If True, merge results with existing file instead of overwriting
    """
    # Normalize method names to canonical solver names.
    methods = [_normalize_method_name(m) for m in methods]

    # If we only run SingleLLM, keep ALL artifacts under outputs/single_llm to avoid
    # colliding with/overwriting outputs/baselines artifacts (same filenames).
    single_llm_only = bool(methods) and all(_is_single_llm(m) for m in methods)
    mixed_with_single_llm = (not single_llm_only) and ('SingleLLM' in methods)
    root_dir_name = "single_llm" if single_llm_only else "baselines"

    output_dir = os.path.join(cfg.output_path, root_dir_name, cfg.dataset_name, cfg.problem_size)
    os.makedirs(output_dir, exist_ok=True)
    logger = setup_logger('baseline_comparison', output_dir)

    # Build problem config
    ds = cfg.dataset_config
    scale = cfg.scale_config
    problem_cfg = {
        'mode': cfg.mode,
        'test_problem_id': cfg.test_problem_id,
        'problem_size': cfg.problem_size,
        'problem_num': cfg.problem_num,
        'regenerate_problems': cfg.regenerate_problems,
        'data_root_path': ds['data_root_path'],
        'dataset_path': ds['dataset_path'],
        'roi_range': ds['roi_range'],
        'date': ds['date'],
        'time_period': scale['time_period'],
        'time_interval': ds['time_interval'],
        'st_grid_size': scale['st_grid_size'],
        'total_budget': scale['total_budget'],
        'worker_num': scale['worker_num'],
        'reward_per_step': scale['reward_per_step'],
        'travel_speed': scale['travel_speed'],
    }

    sampler = ProblemSampler(problem_config=problem_cfg, logger=logger)
    problems = sampler.sample_problems()

    if not problems:
        logger.warning(f"No problems generated for {cfg.dataset_name}/{cfg.problem_size}")
        return [], {}

    # Setup SingleLLM base logging directory if needed
    single_llm_base_dir = None
    if 'SingleLLM' in methods:
        single_llm_base_dir = os.path.join(cfg.output_path, "single_llm", cfg.dataset_name, cfg.problem_size)
        os.makedirs(single_llm_base_dir, exist_ok=True)
        logger.info(f"SingleLLM logs will be saved under: {single_llm_base_dir}")

    # Load geographic attributes
    geo_attr_info = get_land_attr_info(
        cfg.landuse_file_path,
        cfg.crime_file_path,
        scale['st_grid_size'],
        cfg.economic_file_path,
    )

    logger.info(f"=== Baseline Comparison: {len(problems)} problems, methods={methods} ===")

    # Prepare LLM configuration for SingleLLM
    llm_config = None
    if 'SingleLLM' in methods:
        llm_config = {
            'model': cfg.llm.model_name,
            'api_key': cfg.llm.api_key,
            'base_url': cfg.llm.base_url,
            'temperature': cfg.llm.temperature,
            'max_tokens': cfg.llm.max_tokens,
        }
        logger.info(f"LLM config prepared: model={llm_config['model']}")

    # Aggregate stats
    stats = defaultdict(lambda: {
        'workers': [], 'cost': [], 'coverage': [], 'entropy': [],
        'objective': [], 'alignment': [], 'runtime': [], 'errors': 0,
        'llm_total_tokens': [], 'llm_api_calls': [],
    })

    all_results = []

    print(f"\nBaseline Comparison: {cfg.dataset_name}/{cfg.problem_size}")
    print(f"Methods: {methods}")
    print(f"Problems: {len(problems)}")
    print("=" * 110)

    for idx, problem in enumerate(problems):
        num_workers = len(problem['worker_infos'])
        worker_ids = list(problem['worker_infos'].keys())
        raw_profiles = generate_worker_profiles(num_workers, seed=cfg.random_seed + idx, worker_ids=worker_ids)

        worker_profiles = {wid: profile for wid, profile in zip(worker_ids, raw_profiles)}

        # Per-problem log dir for SingleLLM
        problem_log_dir = None
        if single_llm_base_dir:
            problem_log_dir = os.path.join(single_llm_base_dir, f"problem_{idx}")

        results = compare_single_problem(
            problem['task_settings'], problem['worker_infos'], methods,
            geo_attr_info, worker_profiles, idx,
            single_llm_log_dir=problem_log_dir,
            llm_config=llm_config,
            dataset_name=cfg.dataset_name,
        )
        
        # save each problem's results immediately
        # In mixed runs, keep SingleLLM results OUT of outputs/baselines; they live only in outputs/single_llm.
        results_to_save = results
        if mixed_with_single_llm:
            results_to_save = {k: v for k, v in results.items() if k != 'SingleLLM'}

        problem_results_file = os.path.join(output_dir, f"problem_{idx}_results.json")
        if append_mode and os.path.exists(problem_results_file):
            with open(problem_results_file, 'r') as f:
                existing = json.load(f)
            existing.update(results_to_save)
            results_to_save = existing

        with open(problem_results_file, 'w') as f:
            json.dump(results_to_save, f, indent=2)

        # Also save SingleLLM's per-problem result under outputs/single_llm, even in mixed runs.
        # This keeps SingleLLM artifacts centralized and prevents filename collisions with baselines.
        if single_llm_base_dir and 'SingleLLM' in results:
            single_llm_results_file = os.path.join(single_llm_base_dir, f"problem_{idx}_results.json")
            single_llm_payload = {'SingleLLM': results.get('SingleLLM')}
            if append_mode and os.path.exists(single_llm_results_file):
                try:
                    with open(single_llm_results_file, 'r') as f:
                        existing = json.load(f)
                    existing.update(single_llm_payload)
                    single_llm_payload = existing
                except Exception:
                    pass
            with open(single_llm_results_file, 'w') as f:
                json.dump(single_llm_payload, f, indent=2)
        
        all_results.append(results)

        for method in methods:
            if 'solution' in results.get(method, {}):
                sol = results[method]['solution']
                stats[method]['workers'].append(len(sol.get('selected_workers', [])))
                stats[method]['cost'].append(sol.get('total_cost', 0))
                stats[method]['coverage'].append(sol.get('covered_count', 0))
                stats[method]['entropy'].append(sol.get('entropy', 0))
                stats[method]['objective'].append(sol.get('objective', 0))
                stats[method]['alignment'].append(sol.get('alignment', 0))
                stats[method]['runtime'].append(results[method]['runtime'])
                if method == 'SingleLLM':
                    lu = sol.get('llm_usage') or {}
                    stats[method]['llm_total_tokens'].append(int(lu.get('total_tokens', 0) or 0))
                    stats[method]['llm_api_calls'].append(int(lu.get('api_calls', 0) or 0))
            else:
                stats[method]['errors'] += 1

    # ── Display results ───────────────────────────────────────────────────

    print("\n" + "=" * 110)
    print("AVERAGE PERFORMANCE")
    print("=" * 110)
    header = f"{'Method':<12} {'Workers':<8} {'Cost':<8} {'Coverage':<10} {'Entropy':<10} {'Objective':<10} {'Alignment':<10} {'Time(s)':<8} {'Success':<8}"
    print(header)
    print("-" * 110)

    method_averages = {}

    for method in methods:
        s = stats[method]
        if not s['workers']:
            print(f"{method:<12} {'ERROR':<8}")
            continue

        success_rate = (len(problems) - s['errors']) / len(problems) * 100

        avgs = {}
        for key in ['workers', 'cost', 'coverage', 'entropy', 'objective', 'alignment', 'runtime',
                    'llm_total_tokens', 'llm_api_calls']:
            vals = np.array(s[key]) if s[key] else np.array([])
            if vals.size == 0:
                avgs[key] = 0.0
                avgs[f'std_{key}'] = 0.0
                avgs[f'var_{key}'] = 0.0
            else:
                avgs[key] = float(vals.mean())
                avgs[f'std_{key}'] = float(vals.std())
                avgs[f'var_{key}'] = float(vals.var())
        avgs['success_rate'] = success_rate

        method_averages[method] = avgs

        print(f"{method:<12} {avgs['workers']:<8.1f} {avgs['cost']:<8.1f} "
              f"{avgs['coverage']:<10.1f} {avgs['entropy']:<10.3f} {avgs['objective']:<10.3f} "
              f"{avgs['alignment']:<10.4f} {avgs['runtime']:<8.2f} {success_rate:<8.1f}%")

    print("-" * 110)

    # Standard deviations
    print(f"\n{'STD DEV':<10}", end="")
    print(f"{'Workers':<8} {'Cost':<8} {'Coverage':<10} {'Entropy':<10} {'Objective':<10} {'Alignment':<10} {'Time(s)':<8}")
    print("-" * 110)

    for method in methods:
        if method not in method_averages:
            continue
        a = method_averages[method]
        print(f"{method:<12} {a['std_workers']:<8.2f} {a['std_cost']:<8.2f} "
              f"{a['std_coverage']:<10.2f} {a['std_entropy']:<10.4f} {a['std_objective']:<10.4f} "
              f"{a['std_alignment']:<10.4f} {a['std_runtime']:<8.4f}")

    print("-" * 110)

    # Best method
    if method_averages:
        best = max(method_averages, key=lambda m: method_averages[m]['objective'])
        best_obj = method_averages[best]['objective']
        print(f"\nBest method: {best} (avg objective={best_obj:.3f})")

        for method in methods:
            if method in method_averages:
                obj = method_averages[method]['objective']
                diff = ((obj - best_obj) / best_obj * 100) if best_obj > 0 else 0
                marker = "*" if method == best else " "
                print(f"  {marker} {method}: obj={obj:.3f} ({diff:+.1f}%), "
                      f"align={method_averages[method]['alignment']:.4f}")

    # Save results
    # In mixed runs, keep SingleLLM's summary OUT of outputs/baselines; write it only under outputs/single_llm.
    baselines_methods = methods
    baselines_method_averages = method_averages
    if mixed_with_single_llm:
        baselines_methods = [m for m in methods if m != 'SingleLLM']
        baselines_method_averages = {k: v for k, v in method_averages.items() if k != 'SingleLLM'}

    results_file = os.path.join(output_dir, 'baseline_comparison_results.json')

    if append_mode and os.path.exists(results_file):
        # Load existing results and merge
        with open(results_file, 'r') as f:
            existing = json.load(f)
        existing['method_averages'].update(baselines_method_averages)
        existing['methods'] = sorted(set(existing.get('methods', []) + baselines_methods))
        existing['timestamp'] = time.time()
        result_data = existing
        mode_msg = "appended to"
    else:
        result_data = {
            'dataset': cfg.dataset_name,
            'problem_size': cfg.problem_size,
            'num_problems': len(problems),
            'methods': baselines_methods,
            'method_averages': baselines_method_averages,
            'timestamp': time.time(),
        }
        mode_msg = "saved to"

    with open(results_file, 'w') as f:
        json.dump(result_data, f, indent=2)

    logger.info(f"Results {mode_msg} {results_file}")

    if mixed_with_single_llm and single_llm_base_dir and ('SingleLLM' in method_averages):
        single_llm_summary_file = os.path.join(single_llm_base_dir, 'baseline_comparison_results.json')
        single_llm_data = {
            'dataset': cfg.dataset_name,
            'problem_size': cfg.problem_size,
            'num_problems': len(problems),
            'methods': ['SingleLLM'],
            'method_averages': {'SingleLLM': method_averages.get('SingleLLM')},
            'timestamp': time.time(),
        }
        with open(single_llm_summary_file, 'w') as f:
            json.dump(single_llm_data, f, indent=2)
        logger.info(f"SingleLLM summary saved to {single_llm_summary_file}")

    if single_llm_only:
        _write_single_llm_batch_summary(output_dir, cfg, problems, all_results, logger)

    for method, avgs in method_averages.items():
        logger.info(
            f"{method}: obj={avgs['objective']:.3f} (std={avgs['std_objective']:.4f}), "
            f"align={avgs['alignment']:.4f} (std={avgs['std_alignment']:.4f}), "
            f"time={avgs['runtime']:.2f}s, success={avgs['success_rate']:.0f}%"
        )

    return all_results, method_averages


def print_summary(all_summaries, methods):
    """Print a consolidated summary table across all dataset×size combos."""
    if not all_summaries:
        return

    print("\n" + "=" * 130)
    print("CROSS-DATASET SUMMARY")
    print("=" * 130)

    header = f"{'Dataset':<16} {'Size':<8} {'Method':<10} {'Coverage':<10} {'Entropy':<10} {'Objective':<10} {'Alignment':<10} {'Time(s)':<8}"
    print(header)
    print("-" * 130)

    for (ds_name, size), method_avgs in all_summaries.items():
        first = True
        for method in methods:
            if method not in method_avgs:
                continue
            a = method_avgs[method]
            ds_col = ds_name if first else ""
            sz_col = size if first else ""
            print(f"{ds_col:<16} {sz_col:<8} {method:<10} "
                  f"{a['coverage']:<10.1f} {a['entropy']:<10.3f} {a['objective']:<10.3f} "
                  f"{a['alignment']:<10.4f} {a['runtime']:<8.2f}")
            first = False
        print("-" * 130)


def main():
    p = argparse.ArgumentParser(description="MAPUS Baseline Comparison")
    p.add_argument("--dataset", type=str, choices=ALL_DATASETS,
                   help="Dataset name (default: all with --all)")
    p.add_argument("--size", type=str, choices=ALL_SIZES,
                   help="Problem scale (default: all with --all)")
    p.add_argument("--all", action="store_true",
                   help="Run all datasets x all sizes")
    p.add_argument("--all-sizes", action="store_true",
                   help="Run all sizes for the specified dataset(s)")
    p.add_argument("--mode", type=str, choices=["test", "validation"])
    p.add_argument("--problem-num", type=int)
    p.add_argument("--methods", nargs="+",
                   default=["RN", "TVPG", "TCPG", "MSA", "MSAGI", "GraphDP", "TradMAPUS"])
    p.add_argument("--append", action="store_true",
                   help="Append results to existing file (merge instead of overwrite)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=str)
    args = p.parse_args()
    args.methods = [_normalize_method_name(m) for m in args.methods]

    # Determine dataset and size lists
    if args.all:
        datasets = ALL_DATASETS
        sizes = ALL_SIZES
    else:
        datasets = [args.dataset] if args.dataset else ALL_DATASETS
        if args.all_sizes:
            sizes = ALL_SIZES
        else:
            sizes = [args.size] if args.size else ["small"]

    # ── Run all combos ────────────────────────────────────────────────────

    total = len(datasets) * len(sizes)
    print("=" * 70)
    print("MAPUS Baseline Comparison")
    print(f"Datasets: {datasets}")
    print(f"Sizes:    {sizes}")
    print(f"Methods:  {args.methods}")
    print(f"Total runs: {total}")
    print("=" * 70)

    all_summaries = {}  # (dataset, size) -> method_averages
    run_idx = 0

    for size in sizes:
        for ds_name in datasets:
            run_idx += 1
            print(f"\n{'#' * 70}")
            print(f"# [{run_idx}/{total}] {ds_name} / {size}")
            print(f"{'#' * 70}")

            cfg = Config()
            cfg.dataset_name = ds_name
            cfg.problem_size = size

            if args.mode:
                cfg.mode = args.mode
            if args.problem_num is not None:
                cfg.problem_num = args.problem_num
            if args.seed is not None:
                cfg.random_seed = args.seed
            if args.output:
                cfg.output_path = args.output

            try:
                _, method_averages = run_comparison(cfg, args.methods, append_mode=args.append)
                all_summaries[(ds_name, size)] = method_averages
            except Exception as e:
                print(f"ERROR: {ds_name}/{size} failed: {e}")
                import traceback
                traceback.print_exc()
                all_summaries[(ds_name, size)] = {}

    # ── Cross-dataset summary ─────────────────────────────────────────────

    if total > 1:
        print_summary(all_summaries, args.methods)

    # Save consolidated results
    output_base = args.output if args.output else "outputs"
    summary_root = "single_llm" if (args.methods and all(_is_single_llm(m) for m in args.methods)) else "baselines"
    summary_file = os.path.join(output_base, summary_root, "baseline_summary.json")
    os.makedirs(os.path.dirname(summary_file), exist_ok=True)

    serializable = {}
    for (ds, sz), avgs in all_summaries.items():
        serializable[f"{ds}/{sz}"] = avgs

    with open(summary_file, 'w') as f:
        json.dump({
            'datasets': datasets,
            'sizes': sizes,
            'methods': args.methods,
            'results': serializable,
            'timestamp': time.time(),
        }, f, indent=2)

    print(f"\nSummary saved to {summary_file}")

    # Final pass/fail count
    passed = sum(1 for v in all_summaries.values() if v)
    print(f"\nCompleted: {passed}/{total} runs succeeded")


if __name__ == "__main__":
    main()
