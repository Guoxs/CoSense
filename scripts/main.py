"""
PRISM CLI entry point.

Usage:
  # Single task — run one problem
  python main.py single
  python main.py --test-id 3

  # Batch — run problems sequentially with shared selection history
  python main.py batch --problem-num 20
  python main.py batch --resume 5

  # Common options work with both modes
  python main.py single --model gpt-4o --dataset T-Drive --size medium
  python main.py batch --model gpt-4o --size large --problem-num 10

  # Instruction scenarios (same flags as exps.sh — shared via add_common_args on single/batch)
  python main.py batch --instruction area_blocked --instruction-value '[[4,3]]'
  python main.py batch --instruction area_blocked --instruction-value '[[[4,3]],[[6,6]],[[7,7]]]'
  python main.py single --instruction bad_weather --instruction-value '0.5'
"""

import ast
import os
import json
import sys
import time
import asyncio
import argparse
import numpy as np
from datetime import datetime
from typing import Any

from agents import set_tracing_disabled
set_tracing_disabled(True)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import (
    Config,
    DATASETS,
    INSTRUCTIONS,
    normalize_mid_path_visiting_schedule,
    normalize_specific_data_collection_schedule,
)


def _all_problem_size_choices():
    sizes = set()
    for ds in DATASETS.values():
        sizes.update(ds.get("problem_scales", {}).keys())
    return sorted(sizes)
from src.utils import setup_logger, get_land_attr_info
from src.core.profiles import generate_worker_profiles
from src.problem_sampler import ProblemSampler
from src.core.alignment import batch_worker_match_scores
from src.baselines.solver import get_baseline_solution
from src.agents.coordinator import CoordinatorAgent
from src.core.memory import BatchMemory


# ── History persistence ───────────────────────────────────────────────────

def load_history(path: str) -> dict:
    """Load selection history from JSON. Returns {} on missing/corrupt file."""
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, 'r') as f:
            data = json.load(f)
        return {str(k): int(v) for k, v in data.items()}
    except Exception:
        return {}


def save_history(path: str, records: dict):
    """Save selection history to JSON."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(records, f, indent=2)


# ── CLI ───────────────────────────────────────────────────────────────────

def add_common_args(p):
    """Add arguments shared by both single and batch subcommands."""
    # LLM
    p.add_argument("--model", type=str, help="LLM model name")
    p.add_argument("--base-url", type=str, help="LLM API base URL")
    p.add_argument("--api-key", type=str, help="LLM API key")
    p.add_argument("--temperature", type=float, help="LLM temperature")

    # Dataset
    p.add_argument("--dataset", type=str, choices=["T-Drive", "Grab-Posisi", "citibike_nyc", "divvy_chicago", "london_bikes"], help="Dataset name")
    p.add_argument("--size", type=str, choices=_all_problem_size_choices(), help="Problem scale")

    # Algorithm
    p.add_argument("--baseline", type=str, help="Baseline: shortest, RN, TVPG, TCPG, MSA, MSAGI, GraphDP")
    p.add_argument("--selection", type=str, help="Selection: fairness, UR, CG, LS, llm")
    p.add_argument(
        "--instruction",
        type=str,
        help=f"Instruction scenario key (see INSTRUCTIONS in config). Allowed: {', '.join(sorted(INSTRUCTIONS))}",
    )
    p.add_argument(
        "--instruction-value",
        type=str,
        default=None,
        help="Optional JSON for template {value}: a single value for all problems, or a JSON list "
        "with one entry per problem index (batch: length >= problem-num; index i used for problem i)",
    )

    # Algorithm parameters
    p.add_argument("--beta", type=float, help="Selection trade-off β")
    p.add_argument("--lambda", type=float, dest="utility_lambda", help="Utility trade-off λ")
    p.add_argument("--max-refine", type=int, help="Max refinement iterations (I_max)")
    p.add_argument("--max-nego-rounds", type=int, help="Max negotiation rounds per pair (K)")
    p.add_argument("--max-pair-attempts", type=int, help="Max pair attempts (N)")
    p.add_argument(
        "--parallel-path-collection",
        action="store_true",
        help="Run all participants' path planning in parallel without sequential CoverageMemory "
        "(overlap may be higher until negotiation)",
    )

    # Output
    p.add_argument("--output", type=str, help="Output directory")
    p.add_argument("--experiment", type=str, help="Experiment name")
    p.add_argument(
        "--run-subdir",
        type=str,
        help="Result subdir under dataset/size/model (replaces instruction_type in output path)",
    )
    p.add_argument(
        "--problem-sets-file",
        type=str,
        help="Path to problem_sets JSONL (overrides default {size}_{mode}.jsonl)",
    )
    p.add_argument("--seed", type=int, help="Random seed")

    # Memory
    p.add_argument("--enable-memory", type=bool, default=True, help="Enable cross-problem batch memory learning (default: True)")
    p.add_argument("--memory-file", type=str, help="Path to batch_memory.json (default: auto-derive)")


def parse_args():
    p = argparse.ArgumentParser(
        description="MAPUS: LLM-based Multi-Agent framework for Participant Urban Sensing"
    )
    sub = p.add_subparsers(dest="command", help="Run mode")

    # ── single: run one problem ──
    sp_single = sub.add_parser("single", help="Run a single task")
    sp_single.add_argument("--test-id", type=int, default=0, help="Problem index to run (default: 0)")
    add_common_args(sp_single)

    # ── batch: run problems sequentially with shared history ──
    sp_batch = sub.add_parser("batch", help="Run tasks sequentially with shared selection history")
    sp_batch.add_argument("--problem-num", type=int, default=20, help="Number of problems (default: 20)")
    sp_batch.add_argument("--resume", type=int, default=0, help="Resume from problem N")
    sp_batch.add_argument("--history-file", type=str, help="Path to selection history JSON")
    sp_batch.add_argument("--clear-history", action="store_true", help="Ignore existing history and start fresh")
    add_common_args(sp_batch)

    args = p.parse_args()

    # Default to single if no subcommand given
    if args.command is None:
        p.print_help()
        p.exit(1)

    return args


def _is_coord_pair(item: Any) -> bool:
    """True if item looks like a single grid coordinate [x, y] (or (x, y))."""
    return (
        isinstance(item, (list, tuple))
        and len(item) >= 2
        and all(isinstance(x, (int, float)) for x in item[:2])
    )


def is_per_problem_instruction_schedule(instruction_value: Any, num_problems: int) -> bool:
    """
    Distinguish a per-problem value list from a single template value that is itself a list
    (e.g. area_blocked cells ``[[4,3],[8,3]]``).

    Schedule: length == num_problems and entries are full template values (not bare coordinate pairs).
    """
    if not isinstance(instruction_value, list) or num_problems <= 0:
        return False
    if len(instruction_value) != num_problems:
        return False
    if num_problems == 1:
        return not _is_coord_pair(instruction_value[0])
    return not all(_is_coord_pair(v) for v in instruction_value)


def parse_instruction_value_arg(raw: str | None) -> Any:
    """Parse --instruction-value CLI string into a scalar or list."""
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "":
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(text)
        except (SyntaxError, ValueError):
            return text


def resolve_instruction_value(
    instruction_value: Any, problem_idx: int, num_problems: int
) -> Any:
    """
    Resolve the instruction value for one problem.
    Scalar / single list template → same for every index; schedule list → value[problem_idx].
    """
    if instruction_value is None:
        return None
    if is_per_problem_instruction_schedule(instruction_value, num_problems):
        if problem_idx < 0 or problem_idx >= len(instruction_value):
            raise IndexError(
                f"instruction_value schedule length is {len(instruction_value)}, "
                f"but problem index {problem_idx} is out of range"
            )
        return instruction_value[problem_idx]
    return instruction_value


def validate_instruction_value_schedule(
    instruction_value: Any, num_problems: int, *, resume: int = 0
) -> None:
    """Ensure a per-problem value schedule covers all problem indices (0 .. num_problems-1)."""
    if not is_per_problem_instruction_schedule(instruction_value, num_problems):
        return
    if num_problems <= 0:
        return
    _ = resume  # resume still indexes into the same schedule from 0


def build_config(args) -> Config:
    """Build Config from CLI args."""
    cfg = Config()

    # Mode mapping
    if args.command == "single":
        cfg.mode = "test"
        cfg.test_problem_id = args.test_id
        cfg.problem_num = 1
    else:
        cfg.mode = "validation"
        cfg.problem_num = args.problem_num
        cfg.resume_num = args.resume
        if hasattr(args, 'history_file') and args.history_file:
            cfg.history_file = args.history_file

    # LLM
    if args.model:
        cfg.llm.model_name = args.model
    if args.base_url:
        cfg.llm.base_url = args.base_url
    if args.api_key:
        cfg.llm.api_key = args.api_key
    if args.temperature is not None:
        cfg.llm.temperature = args.temperature

    # Dataset
    if args.dataset:
        cfg.dataset_name = args.dataset
    if args.size:
        cfg.problem_size = args.size

    # Algorithm
    if args.baseline:
        cfg.baseline = args.baseline
    if args.selection:
        cfg.selection_method = args.selection
    if args.instruction:
        if args.instruction not in INSTRUCTIONS:
            raise ValueError(
                f"Unknown --instruction {args.instruction!r}. "
                f"Choose one of: {', '.join(sorted(INSTRUCTIONS))}"
            )
        cfg.instruction_type = args.instruction
    if getattr(args, "instruction_value", None) is not None:
        cfg.instruction_value = parse_instruction_value_arg(args.instruction_value)
        if cfg.instruction_type == "mid_path_visiting":
            cfg.instruction_value = normalize_mid_path_visiting_schedule(
                cfg.instruction_value
            )
        if cfg.instruction_type == "specific_data_collection":
            cfg.instruction_value = normalize_specific_data_collection_schedule(
                cfg.instruction_value
            )

    # Algorithm parameters
    if args.beta is not None:
        cfg.selection_beta = args.beta
    if args.utility_lambda is not None:
        cfg.utility_lambda = args.utility_lambda
    if args.max_refine is not None:
        cfg.max_refine_iterations = args.max_refine
    if args.max_nego_rounds is not None:
        cfg.max_negotiation_rounds = args.max_nego_rounds
    if args.max_pair_attempts is not None:
        cfg.max_pair_attempts = args.max_pair_attempts
    if getattr(args, "parallel_path_collection", False):
        cfg.parallel_path_collection = True

    # Output
    if args.output:
        cfg.output_path = args.output
    if getattr(args, "run_subdir", None):
        cfg.run_subdir = args.run_subdir
    if getattr(args, "problem_sets_file", None):
        cfg.problem_sets_file = args.problem_sets_file
    if args.seed is not None:
        cfg.random_seed = args.seed

    # Memory
    if hasattr(args, 'enable_memory') and args.enable_memory is not None:
        cfg.enable_memory = args.enable_memory
    if hasattr(args, 'memory_file') and args.memory_file:
        cfg.memory_file = args.memory_file

    # Env vars (lowest priority)
    if not args.model:
        cfg.llm.apply_env()

    return cfg


# ── Problem runner ────────────────────────────────────────────────────────

async def run_problem(cfg, problem, problem_idx, logger, geo_attr,
                      his_selection_records=None, batch_memory=None, batch_query_vector=None):
    """Run one problem. Returns (result_dict, updated_history)."""
    task_settings = problem['task_settings']
    worker_infos = problem['worker_infos']

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    task_name = f"#{problem_idx}_{timestamp}"
    task_settings['task_name'] = task_name
    task_settings['reward_per_step'] = cfg.reward_per_step
    task_settings['total_budget'] = cfg.total_budget

    logger.info(f"--- Problem {problem_idx} ({task_name}) ---")
    logger.info(f"Workers: {len(worker_infos)}, Grid: {task_settings['st_grid_size']}")

    # Worker profiles
    worker_ids = list(worker_infos.keys())
    profiles_list = generate_worker_profiles(len(worker_infos), seed=cfg.random_seed + problem_idx, worker_ids=worker_ids)
    worker_profiles = {wid: profile for wid, profile in zip(worker_ids, profiles_list)}

    # Baseline
    logger.info(f"Running baseline: {cfg.baseline}")
    baseline_result = get_baseline_solution(task_settings, worker_infos, method=cfg.baseline)
    if baseline_result:
        logger.info(f"Baseline: obj={baseline_result.get('objective', 0):.3f}")

    baseline_paths = {}
    if baseline_result:
        baseline_paths = baseline_result.get('worker_paths') or {}

    algo_params = {
        'selection_beta': cfg.selection_beta,
        'selection_epsilon': cfg.selection_epsilon,
        'max_negotiation_rounds': cfg.max_negotiation_rounds,
        'max_pair_attempts': cfg.max_pair_attempts,
        'overlap_threshold': cfg.overlap_threshold,
        'max_refine_iterations': cfg.max_refine_iterations,
        'utility_lambda': cfg.utility_lambda,
        'parallel_path_collection': cfg.parallel_path_collection,
        'enable_preference_aware_routes': cfg.enable_preference_aware_routes,
        'enable_fairness_selection': cfg.enable_fairness_selection,
        'enable_llm_tiebreak': cfg.enable_llm_tiebreak,
        'enable_negotiation': cfg.enable_negotiation,
        'baseline_worker_paths': baseline_paths,
    }

    llm_config = {
        'model_name': cfg.llm.model_name,
        'base_url': cfg.llm.base_url,
        'api_key': cfg.llm.api_key,
        'temperature': cfg.llm.temperature,
    }

    problem_logger_path = os.path.join(cfg.logger_path, task_name)

    # Log history state
    if his_selection_records:
        total_sel = sum(his_selection_records.values())
        logger.info(f"Using selection history: {len(his_selection_records)} workers, {total_sel} total prior selections")

    instruction_value = resolve_instruction_value(
        cfg.instruction_value, problem_idx, cfg.problem_num
    )
    logger.info(f"Instruction value (problem {problem_idx}): {instruction_value!r}")

    coordinator = CoordinatorAgent(
        task_settings=task_settings,
        worker_infos=worker_infos,
        worker_profiles=worker_profiles,
        geo_attr_info=geo_attr,
        llm_config=llm_config,
        algorithm_params=algo_params,
        logger_path=problem_logger_path,
        his_selection_records=his_selection_records,
        batch_memory=batch_memory,
        batch_query_vector=batch_query_vector,
    )

    result = await coordinator.run(
        instruction_type=cfg.instruction_type,
        instruction_value=instruction_value,
    )
    updated_records = result.get('his_selection_records', {})

    # Compute alignment score
    alignment = 0.0
    if geo_attr is not None and not geo_attr.empty and result.get('worker_paths'):
        try:
            scores = batch_worker_match_scores(geo_attr, result['worker_paths'], worker_profiles)
            alignment = sum(scores.values()) / len(scores) if scores else 0.0
        except Exception:
            pass
    result['alignment'] = round(alignment, 4)

    # Save per-problem result
    result_path = os.path.join(problem_logger_path, 'result.json')
    with open(result_path, 'w') as f:
        json.dump({
            'problem_idx': problem_idx,
            'task_name': task_name,
            'config': {
                'model': cfg.llm.model_name,
                'dataset': cfg.dataset_name,
                'size': cfg.problem_size,
                'baseline': cfg.baseline,
                'selection': cfg.selection_method,
                'instruction_type': cfg.instruction_type,
                'instruction_value': instruction_value,
                'parallel_path_collection': cfg.parallel_path_collection,
                'enable_preference_aware_routes': cfg.enable_preference_aware_routes,
                'enable_fairness_selection': cfg.enable_fairness_selection,
                'enable_llm_tiebreak': cfg.enable_llm_tiebreak,
                'enable_negotiation': cfg.enable_negotiation,
            },
            'baseline': baseline_result,
            'agent_result': {
                'metrics': result['metrics'],
                'alignment': alignment,
                'worker_paths': result.get('worker_paths', {}),
                'selected_workers': result['selected_workers'],
                'failed_pairs': result.get('failed_pairs', []),
                'llm_usage': result.get('llm_usage'),
            },
            'his_selection_records': updated_records,
        }, f, indent=2, default=str)

    logger.info(f"Result: {result['metrics']}, alignment={alignment:.4f}")
    return result, updated_records


# ── Single mode ───────────────────────────────────────────────────────────

async def run_single(cfg, logger):
    """Run a single task — no history persistence."""
    ds = cfg.dataset_config
    scale = cfg.scale_config
    problem_cfg = _build_problem_cfg(cfg, ds, scale)

    sampler = ProblemSampler(problem_config=problem_cfg, logger=logger)
    problems = sampler.sample_problems()

    geo_attr = get_land_attr_info(
        cfg.landuse_file_path,
        cfg.crime_file_path,
        scale['st_grid_size'],
        cfg.economic_file_path,
    )

    logger.info(f"Running single task (problem #{cfg.test_problem_id})")
    result, _ = await run_problem(cfg, problems[0], cfg.test_problem_id, logger, geo_attr)

    print(f"\nResult: {result['metrics']}")
    print(f"Alignment: {result.get('alignment', 0):.4f}")
    print(f"Selected workers: {result['selected_workers']}")


# ── Batch Memory helpers ──────────────────────────────────────────────────

def _build_problem_fingerprint(cfg, problem, worker_profiles):
    """Build problem fingerprint dict for BatchMemory feature vector."""
    task_settings = problem['task_settings']
    st_grid_size = task_settings['st_grid_size']

    # Count workers by type
    type_dist = {}
    for wp in worker_profiles.values():
        wtype = wp.get('type', 'unknown')
        type_dist[wtype] = type_dist.get(wtype, 0) + 1

    # Normalize by total worker count
    total = sum(type_dist.values())
    type_dist_norm = {k: v / total for k, v in type_dist.items()} if total > 0 else {}

    return {
        'dataset': cfg.dataset_name,
        'size': cfg.problem_size,
        'grid': list(st_grid_size),
        'instruction_type': cfg.instruction_type,
        'worker_count': len(worker_profiles),
        'worker_type_distribution': {
            'eco_enthusiast': type_dist_norm.get('eco_enthusiast', 0.0),
            'city_dweller': type_dist_norm.get('city_dweller', 0.0),
            'industrial_worker': type_dist_norm.get('industrial_worker', 0.0),
            'community_helper': type_dist_norm.get('community_helper', 0.0),
            'explorer': type_dist_norm.get('explorer', 0.0),
        },
    }


def _store_experience(batch_mem, result, cfg, worker_profiles, problem):
    """Extract strategy and outcomes from problem result, store in BatchMemory."""
    if not batch_mem or not result:
        return

    # Build problem fingerprint
    problem_fingerprint = _build_problem_fingerprint(cfg, problem, worker_profiles)

    # Build feature vector
    feature_vector = BatchMemory.build_feature_vector(
        problem_fingerprint,
        worker_profiles,
        cfg.instruction_type,
    )

    # Extract outcomes
    metrics = result.get('metrics', {})
    failed_pairs = result.get('failed_pairs', [])

    outcome = {
        'objective': metrics.get('objective', 0.0),
        'alignment': result.get('alignment', 0.0),
        'coverage_fraction': metrics.get('covered_count', 0) / (problem['task_settings']['st_grid_size'][0] * problem['task_settings']['st_grid_size'][1] * problem['task_settings']['st_grid_size'][2]),
        'cost': metrics.get('cost', 0.0),
        'failed_pair_count': len(failed_pairs),
    }

    # Build strategy notes
    strategy_notes = {
        'effective_worker_types': list(set(wp.get('type', 'unknown') for wp in worker_profiles.values())),
        'failed_negotiation_pairs': failed_pairs,
        'num_selected': len(result.get('selected_workers', [])),
    }

    # Generate tips from this problem
    tips = []
    if outcome['objective'] > 0.8:
        tips.append(f"High-objective solution achieved with {len(worker_profiles)} workers on {cfg.dataset_name}.")
    if outcome['alignment'] > 0.7:
        tips.append("Strong preference alignment. LLM path refinement effective.")
    if len(failed_pairs) == 0:
        tips.append("No negotiation failures — worker reroute proposals were acceptable.")
    if outcome['coverage_fraction'] > 0.5:
        tips.append("High spatial coverage achieved. Consider sequential solution collection.")

    # Store in batch memory
    batch_mem.store(
        problem_fingerprint=problem_fingerprint,
        feature_vector=feature_vector,
        outcome=outcome,
        strategy_notes=strategy_notes,
        tips=tips,
    )

# ── Batch mode ────────────────────────────────────────────────────────────

async def run_batch(cfg, args, logger):
    """Run tasks sequentially with shared selection history and batch memory."""
    ds = cfg.dataset_config
    scale = cfg.scale_config
    problem_cfg = _build_problem_cfg(cfg, ds, scale)

    sampler = ProblemSampler(problem_config=problem_cfg, logger=logger)
    problems = sampler.sample_problems()

    geo_attr = get_land_attr_info(
        cfg.landuse_file_path,
        cfg.crime_file_path,
        scale['st_grid_size'],
        cfg.economic_file_path,
    )

    # History setup
    history_file = cfg.history_file or os.path.join(cfg.logger_path, 'selection_history.json')
    clear_history = getattr(args, 'clear_history', False)

    if clear_history:
        his_records = {}
        logger.info("Starting with fresh selection history (--clear-history)")
    else:
        his_records = load_history(history_file)
        if his_records:
            logger.info(f"Loaded history: {len(his_records)} workers, {sum(his_records.values())} total selections")
        else:
            logger.info("Starting with empty selection history")

    # Batch memory setup (for cross-problem learning)
    if cfg.enable_memory:
        memory_file = cfg.memory_file or os.path.join(cfg.logger_path, 'batch_memory.json')
        batch_mem = BatchMemory(memory_file)
        logger.info(f"Batch memory ENABLED: {memory_file}")
    else:
        batch_mem = None
        logger.info("Batch memory DISABLED (--enable-memory=False)")

    validate_instruction_value_schedule(
        cfg.instruction_value, len(problems), resume=cfg.resume_num
    )

    logger.info(f"Running {len(problems)} problems sequentially (resume={cfg.resume_num})")
    logger.info(f"History file: {history_file}")
    if is_per_problem_instruction_schedule(cfg.instruction_value, len(problems)):
        logger.info(
            f"Per-problem instruction schedule ({len(cfg.instruction_value)} entries): "
            f"{cfg.instruction_value!r}"
        )

    # Track metrics across problems for summary
    all_metrics = []

    for idx in range(cfg.resume_num, len(problems)):
        print(f"\n{'='*60}")
        print(f"Problem {idx+1}/{len(problems)}")
        print(f"{'='*60}")

        problem = problems[idx]

        # Generate worker profiles for this problem
        worker_ids = list(problem['worker_infos'].keys())
        profiles_list = generate_worker_profiles(len(problem['worker_infos']), seed=cfg.random_seed + idx, worker_ids=worker_ids)
        worker_profiles = {wid: profile for wid, profile in zip(worker_ids, profiles_list)}

        # Build feature vector for this problem (only if memory enabled)
        batch_query_vector = None
        if cfg.enable_memory and batch_mem is not None:
            problem_fingerprint = _build_problem_fingerprint(cfg, problem, worker_profiles)
            batch_query_vector = BatchMemory.build_feature_vector(
                problem_fingerprint,
                worker_profiles,
                cfg.instruction_type,
            )

        t0 = time.perf_counter()
        result, his_records = await run_problem(
            cfg, problem, idx, logger, geo_attr, his_records,
            batch_memory=batch_mem,
            batch_query_vector=batch_query_vector,
        )
        elapsed_s = time.perf_counter() - t0

        # Store experience in batch memory (only if enabled)
        if cfg.enable_memory and batch_mem is not None:
            _store_experience(batch_mem, result, cfg, worker_profiles, problem)

        # Persist history and batch memory after each problem
        save_history(history_file, his_records)
        if cfg.enable_memory and batch_mem is not None:
            batch_mem.save()

        m = result['metrics']
        tu = (result.get('llm_usage') or {}).get('total_all_agents') or {}
        all_metrics.append({
            'problem_idx': idx,
            'covered_count': m.get('covered_count', 0),
            'entropy': m.get('entropy', 0),
            'objective': m.get('objective', 0),
            'cost': m.get('cost', 0),
            'alignment': result.get('alignment', 0),
            'num_selected': len(result.get('selected_workers', [])),
            'llm_input_tokens': int(tu.get('input_tokens', 0) or 0),
            'llm_output_tokens': int(tu.get('output_tokens', 0) or 0),
            'llm_total_tokens': int(tu.get('total_tokens', 0) or 0),
            'llm_api_calls': int(tu.get('api_calls', 0) or 0),
            'llm_usage': result.get('llm_usage'),
            'runtime_seconds': round(float(elapsed_s), 3),
        })

        # Progress log
        total_sel = sum(his_records.values())
        unique_selected = sum(1 for v in his_records.values() if v > 0)
        logger.info(f"[{idx+1}/{len(problems)}] History: {unique_selected}/{len(his_records)} workers selected at least once, {total_sel} total")
        if cfg.enable_memory and batch_mem is not None:
            logger.info(f"[{idx+1}/{len(problems)}] Batch memory: {len(batch_mem._entries)} problems stored")

    # ── Batch summary ─────────────────────────────────────────────────
    if all_metrics:
        _print_batch_summary(all_metrics, his_records, history_file, logger)


def _merge_per_problem_metrics(existing_per_problem, new_metrics):
    """Merge new per-problem metrics into an existing list by problem_idx."""
    by_idx = {int(m['problem_idx']): m for m in existing_per_problem}
    for m in new_metrics:
        by_idx[int(m['problem_idx'])] = m
    return [by_idx[k] for k in sorted(by_idx)]


def _load_merged_per_problem_metrics(all_metrics, summary_path, logger):
    """Load existing batch_summary.json and replace entries matching problem_idx."""
    per_problem = list(all_metrics)
    if not summary_path or not os.path.exists(summary_path):
        return per_problem

    try:
        with open(summary_path, 'r') as f:
            existing = json.load(f)
        existing_pp = existing.get('per_problem') or []
        if not existing_pp:
            return per_problem
        per_problem = _merge_per_problem_metrics(existing_pp, all_metrics)
        updated_idxs = sorted(int(m['problem_idx']) for m in all_metrics)
        logger.info(
            f"Merged batch summary at {summary_path}: "
            f"updated problem_idx {updated_idxs}, total {len(per_problem)} problems"
        )
    except Exception as exc:
        logger.warning(f"Could not merge existing batch summary ({summary_path}): {exc}")
    return per_problem


def _print_batch_summary(all_metrics, his_records, history_file, logger):
    """Print summary statistics for a batch run."""
    summary_dir = os.path.dirname(history_file)
    summary_path = os.path.join(summary_dir, 'batch_summary.json')
    per_problem = _load_merged_per_problem_metrics(all_metrics, summary_path, logger)
    n = len(per_problem)

    objectives = [m['objective'] for m in per_problem]
    coverages = [m['covered_count'] for m in per_problem]
    entropies = [m['entropy'] for m in per_problem]
    alignments = [m['alignment'] for m in per_problem]
    costs = [m['cost'] for m in per_problem]
    llm_in = [m.get('llm_input_tokens', 0) for m in per_problem]
    llm_out = [m.get('llm_output_tokens', 0) for m in per_problem]
    llm_tot = [m.get('llm_total_tokens', 0) for m in per_problem]
    llm_calls = [m.get('llm_api_calls', 0) for m in per_problem]
    runtimes = [float(m.get('runtime_seconds', 0) or 0) for m in per_problem]

    print(f"\n{'='*70}")
    print(f"BATCH SUMMARY ({n} problems)")
    print(f"{'='*70}")
    print(f"{'Metric':<15} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
    print(f"{'-'*55}")

    for name, vals in [
        ('Objective', objectives),
        ('Coverage', coverages),
        ('Entropy', entropies),
        ('Alignment', alignments),
        ('Cost', costs),
        ('LLM total tokens', llm_tot),
        ('LLM API calls', llm_calls),
        ('Runtime (s)', runtimes),
    ]:
        arr = np.array(vals)
        print(f"{name:<15} {arr.mean():>10.3f} {arr.std():>10.3f} {arr.min():>10.3f} {arr.max():>10.3f}")

    print(f"\nSelection fairness:")
    counts = list(his_records.values())
    if counts:
        arr = np.array(counts)
        never_selected = sum(1 for v in counts if v == 0)
        print(f"  Workers tracked: {len(counts)}")
        print(f"  Never selected:  {never_selected}")
        print(f"  Selection counts: mean={arr.mean():.1f}, std={arr.std():.1f}, min={arr.min()}, max={arr.max()}")

    print(f"\nHistory saved to: {history_file}")
    print(f"{'='*70}")

    # Also log
    logger.info(f"Batch summary: {n} problems, "
                f"avg_obj={np.mean(objectives):.3f}, "
                f"avg_align={np.mean(alignments):.4f}, "
                f"avg_cost={np.mean(costs):.1f}, "
                f"avg_llm_total_tokens={np.mean(llm_tot):.1f}, "
                f"avg_llm_api_calls={np.mean(llm_calls):.2f}, "
                f"avg_runtime_s={np.mean(runtimes):.2f}")

    # Save summary JSON
    with open(summary_path, 'w') as f:
        json.dump({
            'num_problems': n,
            'per_problem': per_problem,
            'averages': {
                'objective': float(np.mean(objectives)),
                'coverage': float(np.mean(coverages)),
                'entropy': float(np.mean(entropies)),
                'alignment': float(np.mean(alignments)),
                'cost': float(np.mean(costs)),
                'llm_input_tokens': float(np.mean(llm_in)),
                'llm_output_tokens': float(np.mean(llm_out)),
                'llm_total_tokens': float(np.mean(llm_tot)),
                'llm_api_calls': float(np.mean(llm_calls)),
                'runtime_seconds': float(np.mean(runtimes)),
            },
            'std': {
                'objective': float(np.std(objectives)),
                'coverage': float(np.std(coverages)),
                'entropy': float(np.std(entropies)),
                'alignment': float(np.std(alignments)),
                'cost': float(np.std(costs)),
                'llm_input_tokens': float(np.std(llm_in)),
                'llm_output_tokens': float(np.std(llm_out)),
                'llm_total_tokens': float(np.std(llm_tot)),
                'llm_api_calls': float(np.std(llm_calls)),
                'runtime_seconds': float(np.std(runtimes)),
            },
            'runtime_seconds': {
                'mean': float(np.mean(runtimes)),
                'std': float(np.std(runtimes)),
                'min': float(np.min(runtimes)),
                'max': float(np.max(runtimes)),
                'sum': float(np.sum(runtimes)),
            },
            'his_selection_records': his_records,
        }, f, indent=2)
    logger.info(f"Batch summary saved to {summary_path}")


# ── Helpers ───────────────────────────────────────────────────────────────

def _build_problem_cfg(cfg, ds, scale):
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
    if cfg.problem_sets_file:
        problem_cfg['problem_sets_file'] = cfg.problem_sets_file
    return problem_cfg


# ── Entry point ───────────────────────────────────────────────────────────

async def main():
    args = parse_args()
    cfg = build_config(args)

    os.makedirs(cfg.logger_path, exist_ok=True)
    logger = setup_logger("MAPUS", output_path=cfg.logger_path)

    logger.info(f"MAPUS — {args.command} mode")
    logger.info(f"Model: {cfg.llm.model_name} @ {cfg.llm.base_url}")
    logger.info(f"Dataset: {cfg.dataset_name}/{cfg.problem_size}")
    logger.info(f"Baseline: {cfg.baseline}, Selection: {cfg.selection_method}")
    if cfg.instruction_value is None:
        instr_log = " (template placeholder from config)"
    elif is_per_problem_instruction_schedule(cfg.instruction_value, cfg.problem_num):
        instr_log = (
            f", per-problem schedule (len={len(cfg.instruction_value)})="
            f"{cfg.instruction_value!r}"
        )
    elif isinstance(cfg.instruction_value, list):
        instr_log = f", value_override (list)={cfg.instruction_value!r}"
    else:
        instr_log = f", value_override={cfg.instruction_value!r}"
    logger.info(f"Instruction: type={cfg.instruction_type}{instr_log}")
    logger.info(f"Output: {cfg.logger_path}")

    if args.command == "single":
        await run_single(cfg, logger)
    else:
        await run_batch(cfg, args, logger)


if __name__ == "__main__":
    asyncio.run(main())
