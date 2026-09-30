"""Run MAPUS baselines under adaptation scenarios.

The six non-LLM methods retain their original worker-selection implementations.
The optional SingleLLM method reuses the existing single-agent baseline with
scenario requirements injected into its prompt and its submitted paths validated
against hard adaptation constraints. All methods record original and adapted metrics.

SingleLLM-only runs write under ``outputs/single_llm/<dataset>/adaption/<scenario>/<size>``;
other runs write under ``outputs/baselines/<dataset>/adaption/<scenario>/<size>``.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import logging
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, Iterable, List, Mapping, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adaption_baseline import (
    ALL_METHODS,
    METHODS,
    run_legacy_adaptation_baseline,
    run_single_llm_adaptation_baseline,
)
from src.adaption_baseline.scenario_paths import apply_worker_pool_adaptation
from src.config import DATASETS
from src.core.profiles import generate_worker_profiles
from src.utils import get_land_attr_info

SCENARIO_TO_EXPERIMENT_FILE = {
    "area_blocked": "exps_area_blocked.sh",
    "priority_area": "exps_priority_area.sh",
    "mid_path_visiting": "exps_mid_path_visiting.sh",
    "worker_add": "exps_worker_add.sh",
    "worker_remove": "exps_worker_remove.sh",
}
ATTRIBUTE_SCENARIOS = {"high-crime", "low-economic", "vegetation-area"}
ATTRIBUTE_DEFAULTS = {
    "high-crime": [{"type": "high-crime", "value": 0.35}],
    "low-economic": [{"type": "low-economic", "value": 0.25}],
    "vegetation-area": [{"type": "land-use", "value": "vegetation_area"}],
}


def parse_json_or_literal(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(raw)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"invalid instruction value: {raw!r}") from exc


def read_bash_instruction_values(script_path: Path, size: str) -> List[Any]:
    """Read a per-size bash value array without invoking Bash or Python aliases."""
    text = script_path.read_text(encoding="utf-8")
    match = re.search(
        rf"^INSTRUCTION_VALUES_{re.escape(size)}=\(\n(?P<body>.*?)^\)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    if not match:
        raise ValueError(f"{script_path.name} does not define INSTRUCTION_VALUES_{size}")
    values: List[Any] = []
    for line in match.group("body").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            values.append(parse_json_or_literal(ast.literal_eval(line)))
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"cannot parse instruction value in {script_path.name}: {line}") from exc
    if not values:
        raise ValueError(f"{script_path.name} has no instruction values for {size}")
    return values


def make_logger(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"baseline_adaption.{output_dir.as_posix()}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        file_handler = logging.FileHandler(output_dir / "run.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)
    return logger


def resolve_scenario(args: argparse.Namespace) -> tuple[str, Any, str]:
    if args.scenario in ATTRIBUTE_SCENARIOS:
        value = parse_json_or_literal(args.instruction_value) if args.instruction_value else ATTRIBUTE_DEFAULTS[args.scenario]
        return "specific_data_collection", value, args.scenario
    if args.instruction_value:
        return args.scenario, parse_json_or_literal(args.instruction_value), args.scenario
    return args.scenario, None, args.scenario


def load_problems(dataset: str, size: str, override_path: Optional[str]) -> List[dict]:
    path = Path(override_path) if override_path else ROOT / "datasets" / dataset / "problem_sets" / f"{size}_validation.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"problem set not found: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def get_geo_attributes(dataset: str, size: str):
    config = DATASETS[dataset]
    return get_land_attr_info(
        config["landuse_file_path"],
        config["crime_file_path"],
        config["problem_scales"][size]["st_grid_size"],
        config.get("economic_file_path"),
    )


def instruction_values_for_size(
    args: argparse.Namespace, instruction_type: str, size: str
) -> Optional[List[Any]]:
    if args.instruction_value or args.scenario in ATTRIBUTE_SCENARIOS:
        return None
    script_path = Path(args.experiment_file or SCENARIO_TO_EXPERIMENT_FILE[instruction_type])
    if not script_path.is_absolute():
        script_path = ROOT / script_path
    return read_bash_instruction_values(script_path, size)


def selected_indices(total: int, args: argparse.Namespace) -> List[int]:
    indices = args.problems if args.problems else list(range(args.resume, min(args.resume + args.problem_num, total)))
    invalid = [index for index in indices if index < 0 or index >= total]
    if invalid:
        raise ValueError(f"problem indices outside [0, {total}): {invalid}")
    return indices


TARGET_SCENARIOS = {"priority_area", "high-crime", "low-economic", "vegetation-area"}
HARD_CONSTRAINT_SCENARIOS = {"area_blocked", "mid_path_visiting", "worker_add", "worker_remove"}


def mean_std(values: List[float]) -> Dict[str, Any]:
    """Return population mean/std; ten fixed instances are the full evaluation set."""
    if not values:
        return {"mean": None, "std": None, "count": 0}
    return {
        "mean": round(float(mean(values)), 6),
        "std": round(float(pstdev(values)), 6),
        "count": len(values),
    }


def safe_ratio(numerator: float, denominator: float) -> Optional[float]:
    """Keep a metric undefined rather than silently treating a zero baseline as one."""
    return None if abs(denominator) <= 1e-12 else numerator / denominator * 100.0


def solution_satisfies_adaptation(solution: Mapping[str, Any], output_scenario: str) -> bool:
    """Evaluate z_n against the new hard constraint introduced by the scenario."""
    metadata = solution.get("adaptation_metadata", {})
    scenario = metadata.get("scenario", {})
    selected_workers = set(solution.get("selected_workers", []))
    worker_paths = solution.get("worker_paths", {})
    if output_scenario == "worker_remove":
        removed = set(metadata.get("worker_adaptation", {}).get("removed_worker_ids", []))
        return not bool(selected_workers & removed)
    if output_scenario == "worker_add":
        return not metadata.get("route_replan_failures") and not metadata.get("excluded_workers")
    if output_scenario == "area_blocked":
        blocked = {tuple(cell) for cell in scenario.get("blocked_area", [])}
        return all((point[0], point[1]) not in blocked for path in worker_paths.values() for point in path)
    if output_scenario == "mid_path_visiting":
        required = scenario.get("visited_area_per_worker", {})
        return all(
            set(map(tuple, visit_cells)).issubset({(point[0], point[1]) for point in worker_paths.get(worker_id, [])})
            for worker_id, visit_cells in required.items()
        )
    return False


_SINGLE_LLM_OBJECTIVE_RE = re.compile(r"\bObj=([0-9]+(?:\.[0-9]+)?)")
_SINGLE_LLM_COST_RE = re.compile(r"^\s*Total Cost:\s*([0-9]+(?:\.[0-9]+)?)", re.MULTILINE)
_SINGLE_LLM_WORKER_RE = re.compile(r"^Worker\s+(.+?):\s*$")
_SINGLE_LLM_PATH_RE = re.compile(r"^\s*Path:\s*(\[\[.*\]\])\s*$")


def baseline_solution_path(dataset: str, size: str, problem_idx: int, method: str) -> Path:
    """Return the legacy direct result path used by non-LLM baselines."""
    root = "single_llm" if method == "SingleLLM" else "baselines"
    return ROOT / "outputs" / root / dataset / size / f"problem_{problem_idx}_results.json"


def _load_single_llm_summary(summary_path: Path) -> Optional[Dict[str, Any]]:
    """Parse the historical SingleLLM ``llm_summary.txt`` output format."""
    text = summary_path.read_text(encoding="utf-8", errors="replace")
    objective_matches = _SINGLE_LLM_OBJECTIVE_RE.findall(text)
    cost_matches = _SINGLE_LLM_COST_RE.findall(text)
    if not objective_matches or not cost_matches:
        return None

    worker_paths: Dict[str, list] = {}
    current_worker: Optional[str] = None
    in_worker_paths = False
    for line in text.splitlines():
        if line.strip() == "WORKER PATHS":
            in_worker_paths = True
            continue
        if not in_worker_paths:
            continue
        worker_match = _SINGLE_LLM_WORKER_RE.match(line.strip())
        if worker_match:
            current_worker = worker_match.group(1).strip()
            continue
        path_match = _SINGLE_LLM_PATH_RE.match(line)
        if path_match and current_worker is not None:
            try:
                worker_paths[current_worker] = json.loads(path_match.group(1))
            except json.JSONDecodeError:
                continue

    return {
        "objective": float(objective_matches[-1]),
        "total_cost": float(cost_matches[-1]),
        "worker_paths": worker_paths,
        "selected_workers": list(worker_paths),
    }


def _load_single_llm_default_solution(dataset: str, size: str, problem_idx: int) -> Optional[Dict[str, Any]]:
    """Load SingleLLM default output using the format established in coverage_plot."""
    base = ROOT / "outputs" / "single_llm" / dataset / size
    problem_dir = base / f"problem_{problem_idx}"

    structured_path = problem_dir / "result.json"
    if structured_path.exists():
        payload = json.loads(structured_path.read_text(encoding="utf-8"))
        metrics = payload.get("metrics", payload)
        objective = metrics.get("objective")
        total_cost = metrics.get("total_cost", payload.get("total_cost"))
        worker_paths = payload.get("worker_paths", {})
        if objective is not None and total_cost is not None and worker_paths:
            return {
                "objective": float(objective),
                "total_cost": float(total_cost),
                "worker_paths": worker_paths,
                "selected_workers": list(worker_paths),
            }

    summary_path = problem_dir / "llm_summary.txt"
    if summary_path.exists():
        parsed = _load_single_llm_summary(summary_path)
        if parsed is not None:
            return parsed

    # Compatibility with newer runs that store a direct per-problem JSON result.
    direct_path = baseline_solution_path(dataset, size, problem_idx, "SingleLLM")
    if direct_path.exists():
        payload = json.loads(direct_path.read_text(encoding="utf-8"))
        entry = payload.get("results", payload).get("SingleLLM")
        return entry.get("solution", entry) if entry else None
    return None


def load_before_solution(dataset: str, size: str, problem_idx: int, method: str) -> Optional[Dict[str, Any]]:
    """Load the matching pre-adaptation result in its native baseline format."""
    if method == "SingleLLM":
        return _load_single_llm_default_solution(dataset, size, problem_idx)
    path = baseline_solution_path(dataset, size, problem_idx, method)
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    entry = payload.get("results", payload).get(method)
    return entry.get("solution", entry) if entry else None


def make_single_llm_config(args: argparse.Namespace) -> Dict[str, Any]:
    """Resolve the LLM settings using CLI overrides or the existing MAPUS environment."""
    config = {
        "model": args.llm_model or os.environ.get("MAPUS_MODEL", "gpt-4.1-mini-2025-04-14"),
        "api_key": args.llm_api_key or os.environ.get("MAPUS_API_KEY", ""),
        "base_url": args.llm_base_url or os.environ.get("MAPUS_BASE_URL", ""),
        "temperature": args.llm_temperature,
        "max_tokens": args.llm_max_tokens,
    }
    missing = [key for key in ("api_key", "base_url") if not config[key]]
    if missing:
        raise ValueError(
            "SingleLLM requires MAPUS_API_KEY and MAPUS_BASE_URL, or "
            "the matching --llm-api-key and --llm-base-url arguments."
        )
    return config


def target_activity(solution: Mapping[str, Any], priority_cells: set[tuple[int, int]]) -> float:
    """Count unique spatiotemporal sensing visits in a designated target area."""
    return float(
        len(
            {
                (int(point[0]), int(point[1]), int(point[2]))
                for path in solution.get("worker_paths", {}).values()
                for point in path
                if (int(point[0]), int(point[1])) in priority_cells
            }
        )
    )


def compute_adaptation_metrics(
    *,
    dataset: str,
    size: str,
    problem_idx: int,
    method: str,
    output_scenario: str,
    row: Dict[str, Any],
) -> Dict[str, Optional[float]]:
    """Compute per-instance SR/TIR/RCU/RCC ingredients against the default plan."""
    if "error" in row:
        return {"success": 0.0, "tir": None, "rcu": None, "rcc": None}
    before = load_before_solution(dataset, size, problem_idx, method)
    solution = row["solution"]
    after_cost = float(row["total_cost"])
    after_utility = float(row["objective"])
    before_available = bool(
        before and "total_cost" in before and "objective" in before and "worker_paths" in before
    )
    before_cost = float(before["total_cost"]) if before_available else 0.0
    before_utility = float(before["objective"]) if before_available else 0.0
    priority_cells = {
        tuple(cell)
        for cell in solution.get("adaptation_metadata", {}).get("scenario", {}).get("priority_cells", [])
    }
    before_target = target_activity(before, priority_cells) if before_available and priority_cells else None
    after_target = float(row["priority_covered_count"])
    return {
        "success": (
            100.0 if solution_satisfies_adaptation(solution, output_scenario) else 0.0
        ) if output_scenario in HARD_CONSTRAINT_SCENARIOS else None,
        "tir": safe_ratio(after_target - before_target, before_target) if output_scenario in TARGET_SCENARIOS and before_target is not None else None,
        "rcu": safe_ratio(after_utility, before_utility) if before_available else None,
        "rcc": safe_ratio(after_cost - before_cost, before_cost) if before_available else None,
    }


def summarize_method_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    succeeded = [row for row in rows if "error" not in row]
    result: Dict[str, Any] = {"successful_problems": len(succeeded), "failed_problems": len(rows) - len(succeeded)}
    for key in (
        "runtime_seconds",
        "selected_worker_count",
        "total_cost",
        "covered_count",
        "entropy",
        "objective",
        "priority_covered_count",
        "scenario_weighted_utility",
    ):
        result[f"mean_{key}"] = float(mean(float(row.get(key, 0.0)) for row in succeeded)) if succeeded else 0.0
    metric_names = {"success": "SR", "tir": "TIR", "rcu": "RCU", "rcc": "RCC"}
    for metric, output_name in metric_names.items():
        values = [float(row["adaptation_metrics"][metric]) for row in succeeded if row.get("adaptation_metrics", {}).get(metric) is not None]
        result[output_name] = mean_std(values)
    return result


def collect_method_rows(size_root: Path, method: str) -> List[Dict[str, Any]]:
    """Rebuild one method's summary rows from durable per-problem artifacts."""
    rows: List[Dict[str, Any]] = []
    for path in sorted(
        size_root.glob("problem_*_results.json"),
        key=lambda item: int(item.stem.removeprefix("problem_").removesuffix("_results")),
    ):
        payload = json.loads(path.read_text(encoding="utf-8"))
        row = payload.get("methods", {}).get(method)
        if row is not None:
            rows.append({"problem_idx": payload.get("problem_idx"), **row})
    return rows


def write_metrics_table(output_root: Path, summaries: List[Dict[str, Any]]) -> None:
    """Write machine-readable and CSV mean±std metrics for the adaptation table."""
    rows: List[Dict[str, Any]] = []
    for size_summary in summaries:
        for method, metrics in size_summary["methods"].items():
            row = {"size": size_summary["size"], "method": method}
            for metric in ("SR", "TIR", "RCU", "RCC"):
                values = metrics[metric]
                row[f"{metric}_mean"] = values["mean"]
                row[f"{metric}_std"] = values["std"]
                row[f"{metric}_count"] = values["count"]
            rows.append(row)
    (output_root / "adaptation_metrics.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output_root / "adaptation_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["size", "method", *[f"{metric}_{part}" for metric in ("SR", "TIR", "RCU", "RCC") for part in ("mean", "std", "count")]]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True, choices=[*SCENARIO_TO_EXPERIMENT_FILE, *sorted(ATTRIBUTE_SCENARIOS)])
    parser.add_argument("--dataset", default="T-Drive", choices=sorted(DATASETS))
    parser.add_argument("--sizes", nargs="+", default=["small", "medium", "large"])
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=ALL_METHODS,
        default=list(METHODS),
        help="Baselines to run; add SingleLLM explicitly to enable the API-backed baseline.",
    )
    parser.add_argument("--problem-num", type=int, default=10)
    parser.add_argument("--resume", type=int, default=0)
    parser.add_argument("--problems", nargs="*", type=int)
    parser.add_argument("--instruction-value", help="One JSON/Python value reused for every selected problem")
    parser.add_argument("--experiment-file", help="Override the script providing INSTRUCTION_VALUES_<size>")
    parser.add_argument("--problem-sets-file", help="Override validation JSONL; requires exactly one size")
    parser.add_argument("--priority-weight", type=float, default=2.0)
    parser.add_argument(
        "--reward-per-step",
        type=float,
        default=1.0,
        help=(
            "Cost unit used by adaptation replanning (default: 1.0, matching the "
            "historical default baseline outputs used for comparison)."
        ),
    )
    parser.add_argument("--llm-model", help="SingleLLM model; defaults to MAPUS_MODEL or the configured project default")
    parser.add_argument("--llm-api-key", help="SingleLLM API key; defaults to MAPUS_API_KEY")
    parser.add_argument("--llm-base-url", help="SingleLLM API base URL; defaults to MAPUS_BASE_URL")
    parser.add_argument("--llm-temperature", type=float, default=0.8)
    parser.add_argument("--llm-max-tokens", type=int, default=4096)
    parser.add_argument("--msa-num-starts", type=int, default=5)
    parser.add_argument("--msa-max-iterations", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true", help="Recompute completed per-problem result files")
    parser.add_argument(
        "--output",
        help=(
            "Output root. Defaults to outputs/single_llm for a SingleLLM-only run, "
            "otherwise outputs/baselines."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.problem_sets_file and len(args.sizes) != 1:
        raise ValueError("--problem-sets-file requires exactly one --size")
    if args.problem_num <= 0 or args.msa_num_starts <= 0 or args.msa_max_iterations <= 0:
        raise ValueError("problem count and MSA parameters must be positive")
    if args.priority_weight < 0:
        raise ValueError("--priority-weight must be non-negative")
    if args.reward_per_step <= 0:
        raise ValueError("--reward-per-step must be positive")
    if args.llm_max_tokens <= 0:
        raise ValueError("--llm-max-tokens must be positive")

    single_llm_config = make_single_llm_config(args) if "SingleLLM" in args.methods else None
    instruction_type, constant_value, output_scenario = resolve_scenario(args)
    default_output = ROOT / "outputs" / ("single_llm" if args.methods == ["SingleLLM"] else "baselines")
    output_root = Path(args.output) if args.output else default_output
    output_root = output_root / args.dataset / "adaption" / output_scenario
    overall_path = output_root / "summary.json"
    existing_overall_rows = (
        json.loads(overall_path.read_text(encoding="utf-8")) if overall_path.exists() else []
    )
    overall_by_size = {row["size"]: row for row in existing_overall_rows}

    for size in args.sizes:
        if size not in DATASETS[args.dataset]["problem_scales"]:
            raise ValueError(f"size {size!r} is not configured for {args.dataset}")
        size_root = output_root / size
        logger = make_logger(size_root)
        problems = load_problems(args.dataset, size, args.problem_sets_file)
        indices = selected_indices(len(problems), args)
        scheduled_values = instruction_values_for_size(args, instruction_type, size)
        if scheduled_values is not None and max(indices, default=-1) >= len(scheduled_values):
            raise ValueError(f"{size} has only {len(scheduled_values)} instruction values")
        geo_attr_info = get_geo_attributes(args.dataset, size) if instruction_type == "specific_data_collection" else None
        logger.info(
            "start dataset=%s size=%s scenario=%s instruction=%s problems=%s methods=%s",
            args.dataset, size, output_scenario, instruction_type, indices, args.methods,
        )
        method_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        for problem_idx in indices:
            result_path = size_root / f"problem_{problem_idx}_results.json"
            existing = (
                json.loads(result_path.read_text(encoding="utf-8"))
                if result_path.exists()
                else {}
            )
            per_problem: Dict[str, Any] = dict(existing.get("methods", {}))
            methods_to_run = list(args.methods) if args.overwrite else [
                method
                for method in args.methods
                if method not in per_problem or "error" in per_problem[method]
            ]
            if not methods_to_run:
                logger.info("reuse completed problem=%d methods=%s; refreshing adaptation metrics", problem_idx, args.methods)

            problem = problems[problem_idx]
            task_settings = dict(problem["task_settings"])
            scale = DATASETS[args.dataset]["problem_scales"][size]
            # Historical default baselines use a unit cost of 1.0 at every scale.
            # Keep adaptation selection/replanning on the same cost unit by default.
            task_settings["reward_per_step"] = args.reward_per_step
            task_settings["total_budget"] = scale["total_budget"]
            instruction_value = constant_value if constant_value is not None else scheduled_values[problem_idx]
            logger.info(
                "problem=%d workers=%d methods_to_run=%s value=%s",
                problem_idx,
                len(problem["worker_infos"]),
                methods_to_run,
                json.dumps(instruction_value, ensure_ascii=False),
            )
            single_llm_profiles = None
            if "SingleLLM" in methods_to_run:
                profile_workers, _ = apply_worker_pool_adaptation(
                    problem["worker_infos"], instruction_type, instruction_value
                )
                profile_ids = list(profile_workers)
                profiles = generate_worker_profiles(
                    len(profile_ids), seed=2026 + problem_idx, worker_ids=profile_ids
                )
                single_llm_profiles = dict(zip(profile_ids, profiles))

            for method in methods_to_run:
                started = time.perf_counter()
                logger.info("problem=%d method=%s start", problem_idx, method)
                try:
                    if method == "SingleLLM":
                        solution = run_single_llm_adaptation_baseline(
                            task_settings,
                            problem["worker_infos"],
                            instruction_type,
                            instruction_value,
                            worker_profiles=single_llm_profiles,
                            geo_attr_info=geo_attr_info,
                            llm_config=single_llm_config,
                            log_dir=str(size_root / f"problem_{problem_idx}_single_llm"),
                            priority_weight=args.priority_weight,
                        )
                    else:
                        solution = run_legacy_adaptation_baseline(
                            method,
                            task_settings,
                            problem["worker_infos"],
                            instruction_type,
                            instruction_value,
                            geo_attr_info=geo_attr_info,
                            priority_weight=args.priority_weight,
                            msa_num_starts=args.msa_num_starts,
                            msa_max_iterations=args.msa_max_iterations,
                        )
                    runtime = time.perf_counter() - started
                    row = {
                        "runtime_seconds": round(runtime, 6),
                        "selected_worker_count": len(solution["selected_workers"]),
                        "total_cost": solution["total_cost"],
                        "covered_count": solution["covered_count"],
                        "entropy": solution["entropy"],
                        "objective": solution["objective"],
                        "priority_covered_count": solution["priority_covered_count"],
                        "scenario_weighted_utility": solution["scenario_weighted_utility"],
                        "llm_usage": solution.get("llm_usage", {}),
                        "solution": solution,
                    }
                    per_problem[method] = row
                    logger.info(
                        "problem=%d method=%s done runtime=%.3fs selected=%d coverage=%s objective=%s cost=%s",
                        problem_idx, method, runtime, row["selected_worker_count"], row["covered_count"], row["objective"], row["total_cost"],
                    )
                except Exception as exc:
                    runtime = time.perf_counter() - started
                    row = {"runtime_seconds": round(runtime, 6), "error": f"{type(exc).__name__}: {exc}"}
                    per_problem[method] = row
                    logger.exception("problem=%d method=%s failed", problem_idx, method)

            for method in args.methods:
                row = per_problem[method]
                row["adaptation_metrics"] = compute_adaptation_metrics(
                    dataset=args.dataset,
                    size=size,
                    problem_idx=problem_idx,
                    method=method,
                    output_scenario=output_scenario,
                    row=row,
                )
                method_rows[method].append(row)
                logger.info(
                    "problem=%d method=%s metrics SR=%s TIR=%s RCU=%s RCC=%s",
                    problem_idx,
                    method,
                    row["adaptation_metrics"]["success"],
                    row["adaptation_metrics"]["tir"],
                    row["adaptation_metrics"]["rcu"],
                    row["adaptation_metrics"]["rcc"],
                )

            payload = {
                "dataset": args.dataset,
                "size": size,
                "problem_idx": problem_idx,
                "instruction_type": instruction_type,
                "instruction_value": instruction_value,
                "task_settings": task_settings,
                "methods": per_problem,
            }
            result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.info("problem=%d result saved path=%s", problem_idx, result_path)

        summary_path = size_root / "batch_summary.json"
        existing_summary = (
            json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        )
        merged_methods = dict(existing_summary.get("methods", {}))
        merged_per_problem = dict(existing_summary.get("per_problem", {}))
        for method in args.methods:
            complete_rows = collect_method_rows(size_root, method)
            merged_per_problem[method] = complete_rows
            merged_methods[method] = summarize_method_rows(complete_rows)
        summary = {
            "dataset": args.dataset,
            "size": size,
            "scenario": output_scenario,
            "instruction_type": instruction_type,
            "methods": merged_methods,
            "per_problem": merged_per_problem,
        }
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("summary saved path=%s", summary_path)
        overall_by_size[size] = {
            "size": size,
            "summary_path": str(summary_path),
            "methods": merged_methods,
        }

    size_order = {size: index for index, size in enumerate(("small", "medium", "large"))}
    overall_rows = sorted(overall_by_size.values(), key=lambda row: size_order.get(row["size"], 99))
    overall_path.write_text(json.dumps(overall_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    write_metrics_table(output_root, overall_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
