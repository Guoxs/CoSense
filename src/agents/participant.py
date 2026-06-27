"""
Participant Agent — OpenAI Agents SDK implementation.

Implements Algorithm 1: Preference-Aware Route Generation.
- Iterative LLM refinement loop with utility tracking
- U = λ * preference_alignment + (1-λ) * coverage_gain
- Keeps best route across I_max iterations
"""

import json
import logging
import math
import asyncio
import numpy as np
import pandas as pd
from collections import deque
from typing import Dict, List, Any, Tuple, Optional

from agents import Agent, Runner, function_tool
from src.llm_model import create_chat_completions_model
from openai import AsyncOpenAI

from src.core.models import WorkerPath, AgreementResponse
from src.tools import (
    check_path_feasibility,
    compute_metrics,
    compute_cost,
    _interpolate_path_4neigh,
)
from src.core.alignment import cellwise_preference_match
from src.config import get_specific_data_collection_entry
from src.utils import (
    setup_logger,
    get_high_crime_area_grids,
    get_low_economic_area_grids,
    get_high_landuse_area_grids,
    LANDUSE_AREA_KEYS,
    normalize_landuse_type,
    format_priority_grids_for_llm,
)
from src.llm_usage_stats import (
    model_settings_with_optional_usage,
    record_run_result_usage,
)
from src.core.memory import IterationMemory, CoverageMemory, BatchMemory
from src.agents.json_recovery import recover_worker_path_from_agent_error


# ── Prompts ──────────────────────────────────────────────────────────────────

PARTICIPANT_SYSTEM_PROMPT = """You are a participant agent in an urban sensing task on a 2D spatial-temporal grid of size {grid_x}x{grid_y} with {time_steps} time steps.

Movement rules:
- You can only move up/down/left/right by 1 grid cell per micro-step, or stay.
- When speed={speed} > 1, you may take multiple micro-steps within the SAME time step (so consecutive points may share the same integer t).
- You must not take more than {speed} micro-steps within any single integer time step.
- Path must start at origin at departure time and end at destination at arrival time.
- All coordinates must stay within grid bounds.

Your goal: plan a feasible route that balances spatial-temporal coverage with your personal geographic preferences.

Use the tool 'retrieve_geo_attributes' to query land-use, optional crime risk, and optional economic level for any grid cell before deciding your route.

For specific data-collection instructions, call the matching tool to list priority grids on this map:
- get_high_crime_area_grids — high-crime cells: normalized crime_rate > {crime_rate_min}
- get_low_economic_area_grids — low-economic cells: economic_score < {low_economic_max}
- get_high_landuse_area_grids(landuse_type) — cells where that type has the highest land-use share (dominant type).
  landuse_type: {landuse_types} (or short names e.g. vegetation, industrial, residential).
  Example: instruction "vegetation areas" → get_high_landuse_area_grids("vegetation_area").
"""

REFINE_PATH_PROMPT = """Optimize the route for a worker traveling from {start_point} to {end_point}, speed={speed} grids/step.

Initial path (from shortest-path solver):
{initial_path_str}

Residual steps available for detours: {residual_steps}

Worker profile:
{worker_profile}

{coverage_section}

{iteration_history_section}

{batch_memory_section}

!!! Important instructions: {instructions}

Generate an optimized route by:
1. Using residual steps to add waypoints through areas matching the worker's preferences.
2. Ensuring the path remains feasible (correct start/end, within speed limit, inside grid).
3. Maximizing coverage of UNVISITED cells (see coverage state above).
4. Satisfying coordinator instructions above whenever compatible with feasibility.
5. Avoiding strategies that failed in previous iterations (see iteration history above).

Return ONLY a single JSON object (no markdown, code fences, or extra text):
{{
  "final_path": [[x, y, t], ...],
  "explanation": "Brief reasoning for route choices."
}}
"""

REFINE_RETRY_PROMPT = """Your previous path was infeasible:
{check_info}

Previous path: {previous_path}

Constraints reminder:
- Start: {start_point}, End: {end_point}
- Path length: exactly {K} steps
- Movement: each consecutive waypoint must be a 4-neighborhood move (Manhattan distance ≤ 1) or stay
- Speed: you can take at most {speed} micro-steps within any single integer time step (t may repeat when speed>1)
- Grid bounds: [0, {grid_x}) x [0, {grid_y}), time [0, {time_steps})

!!! Important instructions: {instructions}

Return ONLY a single JSON object (no additional text or multiple objects):
{{
  "final_path": [[x, y, t], ...],
  "explanation": "Brief explanation."
}}
"""

NEGOTIATE_PROMPT = """Evaluate whether this proposed rerouted path is acceptable.

Coordinator instructions (must still be satisfied after rerouting): {instructions}

Proposed path: {proposed_route}
Your current path: {original_route}

Your profile: {worker_profile}

Incentive from coordinator: {incentive}

Accumulated feedback from negotiation partner: {partner_feedback}

Consider:
- How well the new path matches your geographic preferences.
- The incentive offered (weigh against your economic situation).
- Whether key preferred areas are preserved.
- Whether the path still satisfies coordinator instructions.

Return JSON:
{{
  "agreement": true/false,
  "feedback": "Specific feedback on what you like/dislike about the proposed route."
}}
"""


class ParticipantAgent:
    def __init__(
        self,
        task_settings: Dict[str, Any],
        worker_info: List[Any],
        worker_profile: Dict[str, Any],
        geo_attr_info: pd.DataFrame,
        llm_config: Dict[str, Any],
        algorithm_params: Dict[str, Any],
        logger_path: str,
    ):
        self.task_settings = task_settings
        self.worker_id = str(worker_info[0])
        self.worker_data = worker_info[1:]  # [origin, dest, t_dep, t_arr, speed]
        self.worker_profile = worker_profile
        self.geo_attr_info = geo_attr_info
        self.llm_config = llm_config

        # Algorithm 1 parameters
        self.max_refine_iterations = algorithm_params.get('max_refine_iterations', 5)
        self.utility_lambda = algorithm_params.get('utility_lambda', 0.5)
        self.max_retries = 5

        self.worker_path = WorkerPath(final_path=[], explanation="")
        self.instructions = ""
        self.negotiation_instructions = ""

        _default_entry = get_specific_data_collection_entry(None)
        self._crime_rate_min = float(_default_entry.get("value", 0.35))
        self._low_economic_max = 0.3

        self.blocked_area: List[Tuple[int, int]] = []
        self.visited_area: List[Tuple[int, int]] = []
        self.speed_reduction_ratio: float = 1.0

        # Logger
        problem_num = task_settings.get('task_name', 'p0').split("_")[0].split("#")[-1]
        self.logger = setup_logger(
            name=f"problem#{problem_num}_participant_{self.worker_id}",
            output_path=logger_path,
            level=logging.INFO,
        )

        # OpenAI Agents SDK setup
        self.openai_client = AsyncOpenAI(
            base_url=llm_config['base_url'],
            api_key=llm_config['api_key'],
        )
        self.model = create_chat_completions_model(
            model=llm_config['model_name'],
            openai_client=self.openai_client,
        )

        # Build the geo-retrieval tool (closure over self)
        geo_info = self.geo_attr_info
        landuse_types_str = ", ".join(LANDUSE_AREA_KEYS)

        @function_tool
        def retrieve_geo_attributes(x: int, y: int) -> str:
            """Retrieve geographic attributes for grid cell (x, y): land-use fractions, optional crime_rate, optional economic_proxy_score in [0,1]."""
            try:
                cell = geo_info.at[x, y]
                lines = [f"Land-use for ({x}, {y}):"]
                for key in LANDUSE_AREA_KEYS:
                    lines.append(f"  {key}: {(cell.get(key, 0) / 100):.2%}")
                if 'crime_rate' in cell:
                    lines.append(f"  crime_rate: {cell.get('crime_rate', 0.0):.3%}")
                if 'economic_score' in cell:
                    eps = cell.get('economic_score')
                    try:
                        fe = float(eps)
                    except (TypeError, ValueError):
                        fe = float("nan")
                    if not math.isnan(fe):
                        lines.append(f"  economic_score: {fe:.3f} ")
                return "\n".join(lines)
            except Exception as e:
                return f"Error retrieving attributes for ({x}, {y}): {e}"

        self.geo_tool = retrieve_geo_attributes

        @function_tool
        def get_high_crime_area_grids_tool() -> str:
            """List grid cells (x, y) where normalized crime_rate exceeds the coordinator threshold."""
            cells, meta = get_high_crime_area_grids(
                geo_info, threshold=self._crime_rate_min
            )
            return format_priority_grids_for_llm(
                "High-crime", cells, meta, score_label="crime_rate"
            )

        @function_tool
        def get_low_economic_area_grids_tool() -> str:
            """List grid cells (x, y) where economic_score is below the coordinator threshold."""
            cells, meta = get_low_economic_area_grids(
                geo_info, threshold=self._low_economic_max
            )
            return format_priority_grids_for_llm(
                "Low-economic", cells, meta, score_label="economic_score"
            )

        @function_tool
        def get_high_landuse_area_grids_tool(landuse_type: str) -> str:
            """List grid cells (x, y) where landuse_type is the dominant (highest-share) land use.

            Args:
                landuse_type: Land-use key from the map index (see system prompt for full list).
            """
            cells, meta = get_high_landuse_area_grids(geo_info, landuse_type)
            resolved = meta.get("resolved_landuse_type") or normalize_landuse_type(landuse_type) or landuse_type
            short = resolved.replace("_area", "")
            return format_priority_grids_for_llm(
                f"High-{short}", cells, meta, score_label=resolved
            )

        self._high_crime_tool = get_high_crime_area_grids_tool
        self._low_economic_tool = get_low_economic_area_grids_tool
        self.priority_area_tools = [
            self._high_crime_tool,
            self._low_economic_tool,
            get_high_landuse_area_grids_tool,
        ]

        get_high_landuse_area_grids_tool.__doc__ = (
            "List grid cells (x, y) where the given land-use type has the highest share (dominant type).\n\n"
            f"Args:\n"
            f"  landuse_type: one of {landuse_types_str}, or short name "
            f"(vegetation, industrial, institutional, medical, residential, commercial, other)."
        )

        grid_x, grid_y, time_steps = task_settings['st_grid_size']
        origin, dest, t_dep, t_arr, speed = self.worker_data
        self._base_system_prompt = PARTICIPANT_SYSTEM_PROMPT.format(
            grid_x=grid_x,
            grid_y=grid_y,
            time_steps=time_steps,
            speed=speed,
            landuse_types=landuse_types_str,
            crime_rate_min=self._crime_rate_min,
            low_economic_max=self._low_economic_max,
        )
        sys_prompt = self._base_system_prompt

        # Path generation agent (structured output)
        self.path_agent = Agent(
            name=f"participant_{self.worker_id}",
            model=self.model,
            instructions=sys_prompt,
            tools=[self.geo_tool, *self.priority_area_tools],
            output_type=WorkerPath,
            model_settings=model_settings_with_optional_usage(
                model_name=llm_config.get("model_name"),
                temperature=llm_config.get("temperature", 0.8),
            ),
        )

        # Negotiation agent (structured output)
        self.nego_agent = Agent(
            name=f"negotiator_{self.worker_id}",
            model=self.model,
            instructions="You evaluate route proposals and provide feedback based on worker preferences.",
            output_type=AgreementResponse,
            model_settings=model_settings_with_optional_usage(
                model_name=llm_config.get("model_name"),
                temperature=llm_config.get("temperature", 0.8),
            ),
        )

        self.logger.info(f"ParticipantAgent {self.worker_id} initialized.")

        self._llm_usage_totals: Dict[str, int] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "api_calls": 0,
        }

    def reset_llm_usage_stats(self) -> None:
        """Reset per-problem LLM usage counters (called by the coordinator at the start of each run)."""
        self._llm_usage_totals = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "api_calls": 0,
        }

    def log_final_session_summary(
        self,
        final_path: Optional[List[Any]] = None,
        *,
        phase: str = "coordinator_run_complete",
    ) -> None:
        """
        Write worker path, coverage metrics, sensing cost, and LLM usage to this participant's log file.
        ``final_path`` should be the route after coordinator refinement when available.
        """
        path = list(final_path) if final_path is not None else list(self.worker_path.final_path or [])
        wid = str(self.worker_id)
        infos: Dict[str, Any] = {wid: tuple(self.worker_data)}
        worker_paths = {wid: path} if path else {}

        metrics_out: Dict[str, Any] = {}
        cost_out: Dict[str, Any] = {}
        if worker_paths:
            try:
                mr = compute_metrics(worker_paths, infos, tuple(self.task_settings["st_grid_size"]))
                metrics_out = {
                    "covered_count": mr.get("covered_count", 0),
                    "entropy": round(float(mr.get("entropy", 0.0)), 6),
                    "objective": round(float(mr.get("objective", 0.0)), 6),
                }
                info = (mr.get("info") or "").strip()
                if info:
                    metrics_out["feasibility_info"] = info[:800]
                cr = compute_cost(
                    worker_paths,
                    infos,
                    float(self.task_settings.get("reward_per_step", 1.0)),
                )
                cost_out = {"sensing_cost": round(float(cr.get("cost", 0.0)), 4)}
                ci = (cr.get("info") or "").strip()
                if ci:
                    cost_out["cost_info"] = ci[:400]
            except Exception as e:
                metrics_out = {"error": str(e)}
        else:
            metrics_out = {"note": "empty_path"}

        raw_path = json.dumps(path, default=list)
        max_len = 12000
        if len(raw_path) > max_len:
            path_for_log = raw_path[:max_len] + "... (truncated)"
        else:
            path_for_log = raw_path

        u = self._llm_usage_totals
        self.logger.info("---------- Participant final summary (phase=%s) ----------", phase)
        self.logger.info("worker_id=%s", wid)
        self.logger.info("path_waypoint_count=%s", len(path))
        self.logger.info("worker_path_json=%s", path_for_log)
        self.logger.info("coverage_metrics=%s", json.dumps(metrics_out, default=str))
        self.logger.info("cost_metrics=%s", json.dumps(cost_out, default=str))
        self.logger.info(
            "llm_usage_totals input_tokens=%s output_tokens=%s total_tokens=%s api_calls=%s",
            u.get("input_tokens", 0),
            u.get("output_tokens", 0),
            u.get("total_tokens", 0),
            u.get("api_calls", 0),
        )
        self.logger.info("---------- End participant final summary ----------")

    def configure_specific_data_collection(self, instruction_value: Optional[Any] = None) -> None:
        """Apply coordinator thresholds for high-crime / low-economic tools and system prompt."""
        entry = get_specific_data_collection_entry(instruction_value)
        type_token = str(entry.get("type", "")).strip()
        if "value" in entry:
            try:
                threshold = float(entry["value"])
            except (TypeError, ValueError):
                threshold = None
            if type_token == "high-crime" and threshold is not None:
                self._crime_rate_min = threshold
            elif type_token == "low-economic" and threshold is not None:
                self._low_economic_max = threshold

        grid_x, grid_y, time_steps = self.task_settings["st_grid_size"]
        _, _, _, _, speed = self.worker_data
        landuse_types_str = ", ".join(LANDUSE_AREA_KEYS)
        self._base_system_prompt = PARTICIPANT_SYSTEM_PROMPT.format(
            grid_x=grid_x,
            grid_y=grid_y,
            time_steps=time_steps,
            speed=speed,
            landuse_types=landuse_types_str,
            crime_rate_min=self._crime_rate_min,
            low_economic_max=self._low_economic_max,
        )
        self.path_agent.instructions = self._base_system_prompt

        self._high_crime_tool.__doc__ = (
            f"List grid cells (x, y) where normalized crime_rate > {self._crime_rate_min} "
            "(high-crime areas for priority sensing)."
        )
        self._low_economic_tool.__doc__ = (
            f"List grid cells (x, y) where economic_score < {self._low_economic_max} "
            "(low-economic areas for priority sensing)."
        )

    def set_instructions(self, instructions: str, negotiation_instructions: Optional[str] = None):
        """Planning/refinement prompts use ``instructions``; reroute negotiation uses full coordinator context when set."""
        self.instructions = instructions
        self.negotiation_instructions = (
            negotiation_instructions if negotiation_instructions is not None else instructions
        )

    def set_scenario_constraints(self, scenario: Optional[Dict[str, Any]]):
        """
        Apply hard scenario constraints used by feasibility checks:
          - blocked_area: list of forbidden (x, y) cells
          - visited_area: list of (x, y) cells this worker must visit mid-path
          - speed_reduction_ratio: multiplier on the worker's nominal speed
        """
        scenario = scenario or {}
        self.blocked_area = list(scenario.get("blocked_area", []) or [])
        self.visited_area = list(
            scenario.get("visited_area_per_worker", {}).get(str(self.worker_id), []) or []
        )
        try:
            self.speed_reduction_ratio = float(scenario.get("speed_reduction_ratio", 1.0))
        except (TypeError, ValueError):
            self.speed_reduction_ratio = 1.0

    def _endpoints_in_blocked_area(self) -> Tuple[bool, str]:
        if not self.blocked_area:
            return False, ""
        blocked = {(int(x), int(y)) for x, y in self.blocked_area}
        origin, dest, _, _, _ = self.worker_data
        o = (int(origin[0]), int(origin[1]))
        d = (int(dest[0]), int(dest[1]))
        parts = []
        if o in blocked:
            parts.append(f"origin {o}")
        if d in blocked:
            parts.append(f"destination {d}")
        if parts:
            return True, ", ".join(parts) + " in blocked area"
        return False, ""

    def _path_xy_set(self, path: List) -> set:
        """Spatial cells (x, y) visited along a path."""
        return {(int(p[0]), int(p[1])) for p in path if p and len(p) >= 2}

    def _check_visit_areas(self, path: List) -> Tuple[bool, List[Tuple[int, int]]]:
        """
        Verify required mid-path visit cells (mid_path_visiting / visit_area) appear in path.
        Uses the same path interpolation as ``check_path_feasibility``.
        Returns (all_visited, missing_cells).
        """
        if not self.visited_area or not path:
            return True, []
        _, _, _, _, speed = self.worker_data
        effective_speed = float(speed) * self.speed_reduction_ratio
        interp_path = _interpolate_path_4neigh(path, effective_speed)
        cells = self._path_xy_set(interp_path)
        required = [(int(a[0]), int(a[1])) for a in self.visited_area]
        missing = [a for a in required if a not in cells]
        return len(missing) == 0, missing

    def _visit_area_failure_info(self, missing: List[Tuple[int, int]]) -> str:
        return (
            f"Required mid-path visiting area(s) not in path: {missing}. "
            f"The route MUST pass through every coordinate in visit_area {self.visited_area} "
            "(include each (x, y) as a waypoint along the path)."
        )

    def get_profile_str(self) -> str:
        p = self.worker_profile
        return (
            f"ID: {self.worker_id} ({p['gender']}, {p['age']}yo, economic: {p['economic_status']}) - {p['type']}\n"
            f"  Description: {p['description']}\n"
            f"  Hobbies: {', '.join(p['hobbies'])}\n"
            f"  Preferences: {p['preferences']}"
        )

    # ── Algorithm 1: Preference-Aware Route Generation ────────────────────

    async def generate_path_plan(
        self,
        coverage_summary: str = "",
        coverage_memory: Optional["CoverageMemory"] = None,
        batch_memory: Optional["BatchMemory"] = None,
        batch_query_vector: Optional[np.ndarray] = None,
    ) -> WorkerPath:
        """
        Algorithm 1: Iterative refinement with utility tracking.
        R0 = shortest path; for i in 1..I_max: refine, keep best by utility.

        Args:
            coverage_summary: legacy coverage summary string (for backward compat)
            coverage_memory: shared coverage state from coordinator
            batch_memory: cross-problem experience memory
            batch_query_vector: feature vector for current problem
        """
        self.logger.info(f"=== Generating path for worker {self.worker_id} ===")
        origin, dest, t_dep, t_arr, speed = self.worker_data

        in_blocked, blocked_reason = self._endpoints_in_blocked_area()
        if in_blocked:
            msg = f"Cannot plan route: worker {blocked_reason}."
            self.logger.warning(msg)
            return WorkerPath(final_path=[], explanation=msg)

        # Step 1: Generate initial path R0 via shortest-path solver
        initial_paths = self.shortest_path_generation()
        if not initial_paths:
            self.logger.warning("No valid initial path found.")
            return WorkerPath(final_path=[], explanation="No valid initial path.")

        R_star = initial_paths[0]
        visit_ok, missing_visits = self._check_visit_areas(R_star)
        if self.visited_area and not visit_ok:
            self.logger.warning(
                f"Initial path missing required visit_area cells {missing_visits}; "
                "will replan during refinement."
            )
            u_star = -1.0
        else:
            u_star = self._compute_utility(R_star)
        self.logger.info(f"Initial path utility: {u_star:.4f}")

        # Initialize iteration memory for this path generation session
        iter_mem = IterationMemory()

        # Step 2: Iterative refinement (Algorithm 1, lines 4-19)
        for i in range(1, self.max_refine_iterations + 1):
            self.logger.info(f"--- Refinement iteration {i}/{self.max_refine_iterations} ---")

            R_i = await self._llm_refine(
                R_star,
                coverage_summary=coverage_summary,
                coverage_memory=coverage_memory,
                batch_memory=batch_memory,
                batch_query_vector=batch_query_vector,
                iter_mem=iter_mem,
            )

            if R_i is None or len(R_i.final_path) == 0:
                self.logger.info(f"Iteration {i}: LLM returned empty path, skipping.")
                iter_mem.record(
                    iteration=i,
                    path=[],
                    utility=0.0,
                    alignment_score=0.0,
                    coverage_score=0.0,
                    explanation="LLM returned empty path",
                    was_best=False,
                    infeasible=True,
                )
                continue

            # Validate
            check = check_path_feasibility(
                R_i.final_path, self.worker_data,
                st_grid_size=self.task_settings['st_grid_size'],
                blocked_area=self.blocked_area,
                visited_area=self.visited_area,
                speed_reduction_ratio=self.speed_reduction_ratio,
            )

            if not check['feasible']:
                self.logger.info(f"Iteration {i}: path infeasible, attempting fix...")
                R_i = await self._retry_fix(R_i, check['info'])
                if R_i is None:
                    iter_mem.record(
                        iteration=i,
                        path=[],
                        utility=0.0,
                        alignment_score=0.0,
                        coverage_score=0.0,
                        explanation="Retry fix failed",
                        was_best=False,
                        infeasible=True,
                    )
                    continue
                check = check_path_feasibility(
                    R_i.final_path, self.worker_data,
                    st_grid_size=self.task_settings['st_grid_size'],
                    blocked_area=self.blocked_area,
                    visited_area=self.visited_area,
                    speed_reduction_ratio=self.speed_reduction_ratio,
                )
                if not check['feasible']:
                    self.logger.info(f"Iteration {i}: fix failed, skipping.")
                    iter_mem.record(
                        iteration=i,
                        path=[],
                        utility=0.0,
                        alignment_score=0.0,
                        coverage_score=0.0,
                        explanation="Path still infeasible after fix",
                        was_best=False,
                        infeasible=True,
                    )
                    continue

            visit_ok, missing_visits = self._check_visit_areas(R_i.final_path)
            if self.visited_area and not visit_ok:
                self.logger.info(
                    f"Iteration {i}: path feasible but missing visit_area {missing_visits}, replanning..."
                )
                R_i = await self._replan_for_visit_areas(R_i.final_path, missing_visits)
                if R_i is None or not R_i.final_path:
                    iter_mem.record(
                        iteration=i,
                        path=[],
                        utility=0.0,
                        alignment_score=0.0,
                        coverage_score=0.0,
                        explanation=f"Replan failed: visit_area {missing_visits} not in path",
                        was_best=False,
                        infeasible=True,
                    )
                    continue
                check = check_path_feasibility(
                    R_i.final_path, self.worker_data,
                    st_grid_size=self.task_settings['st_grid_size'],
                    blocked_area=self.blocked_area,
                    visited_area=self.visited_area,
                    speed_reduction_ratio=self.speed_reduction_ratio,
                )
                visit_ok, missing_visits = self._check_visit_areas(R_i.final_path)
                if not check['feasible'] or not visit_ok:
                    self.logger.info(
                        f"Iteration {i}: visit_area replan still invalid "
                        f"(feasible={check['feasible']}, missing={missing_visits}), skipping."
                    )
                    iter_mem.record(
                        iteration=i,
                        path=R_i.final_path,
                        utility=0.0,
                        alignment_score=0.0,
                        coverage_score=0.0,
                        explanation="Path still missing required visit_area after replan",
                        was_best=False,
                        infeasible=True,
                    )
                    continue

            # Compute utility and update best
            u_i = self._compute_utility(R_i.final_path)
            align_i = self._compute_alignment_only(R_i.final_path)
            cov_i = self._compute_coverage_only(R_i.final_path)
            was_best = u_i > u_star

            # Record in iteration memory
            iter_mem.record(
                iteration=i,
                path=R_i.final_path,
                utility=u_i,
                alignment_score=align_i,
                coverage_score=cov_i,
                explanation=R_i.explanation,
                was_best=was_best,
                infeasible=False,
            )

            self.logger.info(f"Iteration {i}: utility={u_i:.4f} (best={u_star:.4f})")

            if was_best:
                R_star = R_i.final_path
                u_star = u_i
                self.logger.info(f"Iteration {i}: new best route (utility={u_star:.4f})")

        # If R_star is still the raw shortest path list, wrap it
        if isinstance(R_star, list) and (not isinstance(R_star, WorkerPath)):
            # Pad if needed
            R_star = self._pad_path(R_star)
            self.worker_path = WorkerPath(
                final_path=R_star,
                explanation=f"Best route after {self.max_refine_iterations} iterations (utility={u_star:.4f})"
            )
        else:
            self.worker_path = WorkerPath(final_path=R_star, explanation=f"utility={u_star:.4f}")

        visit_ok, missing_visits = self._check_visit_areas(self.worker_path.final_path)
        if self.visited_area and not visit_ok:
            self.logger.warning(
                f"Final path still missing visit_area {missing_visits}; attempting dedicated replan."
            )
            replanned = await self._replan_for_visit_areas(
                self.worker_path.final_path, missing_visits
            )
            if replanned is not None and replanned.final_path:
                visit_ok, _ = self._check_visit_areas(replanned.final_path)
                if visit_ok:
                    replanned.explanation = (
                        f"{replanned.explanation} "
                        f"(replanned to include visit_area {self.visited_area})"
                    ).strip()
                    self.worker_path = replanned
                else:
                    self.worker_path.explanation += (
                        f" Warning: could not include all visit_area cells {missing_visits}."
                    )
            else:
                self.worker_path.explanation += (
                    f" Warning: could not replan to include visit_area {missing_visits}."
                )

        self.logger.info(f"Final path for {self.worker_id}: {len(self.worker_path.final_path)} waypoints, utility={u_star:.4f}")
        return self.worker_path

    def _compute_utility(self, path) -> float:
        """U = λ * preference_alignment + (1-λ) * coverage_gain"""
        if not path or len(path) == 0:
            return 0.0

        lam = self.utility_lambda

        # Preference alignment via JSD
        pref_score = 0.0
        if self.geo_attr_info is not None and not self.geo_attr_info.empty:
            try:
                pref_score = cellwise_preference_match(
                    self.geo_attr_info,
                    path,
                    self.worker_profile.get('preferences', {}),
                )
            except Exception:
                pref_score = 0.0

        # Coverage: count unique (x,y,t) cells
        unique_cells = len(set((int(p[0]), int(p[1]), int(p[2])) for p in path))
        grid_size = self.task_settings['st_grid_size']
        total_cells = grid_size[0] * grid_size[1] * grid_size[2]
        coverage_score = unique_cells / total_cells if total_cells > 0 else 0.0

        return lam * pref_score + (1 - lam) * coverage_score

    def _compute_alignment_only(self, path) -> float:
        """Compute preference alignment score only (for iteration memory)."""
        if not path or len(path) == 0:
            return 0.0

        if self.geo_attr_info is None or self.geo_attr_info.empty:
            return 0.0

        try:
            return cellwise_preference_match(
                self.geo_attr_info,
                path,
                self.worker_profile.get('preferences', {}),
            )
        except Exception:
            return 0.0

    def _compute_coverage_only(self, path) -> float:
        """Compute coverage score only (for iteration memory)."""
        if not path or len(path) == 0:
            return 0.0

        # Coverage: count unique (x,y,t) cells
        unique_cells = len(set((int(p[0]), int(p[1]), int(p[2])) for p in path))
        grid_size = self.task_settings['st_grid_size']
        total_cells = grid_size[0] * grid_size[1] * grid_size[2]
        return unique_cells / total_cells if total_cells > 0 else 0.0


    async def _llm_refine(
        self,
        current_path,
        coverage_summary: str = "",
        coverage_memory: Optional["CoverageMemory"] = None,
        batch_memory: Optional["BatchMemory"] = None,
        batch_query_vector: Optional[np.ndarray] = None,
        iter_mem: Optional["IterationMemory"] = None,
    ) -> WorkerPath:
        """Call LLM to refine the current best path.

        Args:
            current_path: current best path as list of waypoints
            coverage_summary: legacy coverage summary (for backward compat)
            coverage_memory: shared coverage state from coordinator
            batch_memory: cross-problem experience memory
            batch_query_vector: feature vector for current problem
            iter_mem: iteration memory for this path refinement session
        """
        origin, dest, t_dep, t_arr, speed = self.worker_data
        residual = int((t_arr - t_dep) * speed) - len(current_path) + 1

        if isinstance(current_path, list):
            path_str = str(current_path[:20]) + ("..." if len(current_path) > 20 else "")
        else:
            path_str = str(current_path)

        # Build coverage section
        if coverage_memory is not None:
            coverage_section = coverage_memory.to_prompt_section(self.worker_id)
        else:
            coverage_section = coverage_summary or "No prior coverage data."

        # Build iteration history section
        iteration_history_section = iter_mem.to_prompt_section() if iter_mem else ""

        # Build batch memory section
        batch_memory_section = ""
        if batch_memory is not None and batch_query_vector is not None:
            batch_memory_section = batch_memory.to_prompt_section(
                batch_query_vector,
                context="participant",
                worker_type=self.worker_profile.get('type', ''),
            )

        prompt = REFINE_PATH_PROMPT.format(
            start_point=(origin[0], origin[1], t_dep),
            end_point=(dest[0], dest[1], t_arr),
            speed=speed,
            initial_path_str=path_str,
            residual_steps=max(0, residual),
            worker_profile=self.get_profile_str(),
            coverage_section=coverage_section,
            iteration_history_section=iteration_history_section,
            batch_memory_section=batch_memory_section,
            instructions=self.instructions,
        )

        output = await self._run_path_agent(prompt, "path_refine")
        if output is None:
            self.logger.error("LLM refine error: no valid WorkerPath from model")
        return output

    async def _replan_for_visit_areas(
        self,
        path: List,
        missing: List[Tuple[int, int]],
    ) -> Optional[WorkerPath]:
        """Replan when mid_path_visiting visit_area cells are absent from the path."""
        if not self.visited_area or not missing:
            return None

        check_info = self._visit_area_failure_info(missing)
        bad_path = WorkerPath(
            final_path=path,
            explanation="Path missing required mid-path visit areas",
        )
        for attempt in range(1, self.max_retries + 1):
            self.logger.info(
                f"visit_area replan attempt {attempt}/{self.max_retries} "
                f"(missing={missing})"
            )
            fixed = await self._retry_fix(bad_path, check_info)
            if fixed is None or not fixed.final_path:
                continue

            visit_ok, still_missing = self._check_visit_areas(fixed.final_path)
            check = check_path_feasibility(
                fixed.final_path, self.worker_data,
                st_grid_size=self.task_settings['st_grid_size'],
                blocked_area=self.blocked_area,
                visited_area=self.visited_area,
                speed_reduction_ratio=self.speed_reduction_ratio,
            )
            if check['feasible'] and visit_ok:
                return fixed

            bad_path = fixed
            missing = still_missing or missing
            check_info = self._visit_area_failure_info(missing)
            if check.get('info'):
                check_info = f"{check_info} {check['info']}"

        self.logger.warning(
            f"visit_area replan failed after {self.max_retries} attempts; "
            f"still missing {missing}"
        )
        return None

    async def _retry_fix(self, bad_path: WorkerPath, check_info: str) -> WorkerPath:
        """Try to fix an infeasible path."""
        import json

        origin, dest, t_dep, t_arr, speed = self.worker_data
        grid_x, grid_y, time_steps = self.task_settings['st_grid_size']
        K = int((t_arr - t_dep) * speed)

        prompt = REFINE_RETRY_PROMPT.format(
            check_info=check_info,
            previous_path=bad_path.final_path,
            start_point=(origin[0], origin[1], t_dep),
            end_point=(dest[0], dest[1], t_arr),
            K=K,
            speed=speed,
            grid_x=grid_x,
            grid_y=grid_y,
            time_steps=time_steps,
            instructions=self.instructions,
        )

        output = await self._run_path_agent(prompt, "path_retry_fix")
        if output is None:
            self.logger.error("Retry fix error: no valid WorkerPath from model")
        return output

    async def _run_path_agent(self, prompt: str, usage_suffix: str) -> Optional[WorkerPath]:
        """Run path_agent and recover WorkerPath from markdown-wrapped JSON if needed."""
        label = f"participant_{self.worker_id}.{usage_suffix}"
        try:
            self.logger.debug(f"[LLM Input] {usage_suffix} prompt:\n{prompt}")
            result = await Runner.run(self.path_agent, prompt)
            record_run_result_usage(
                self.logger,
                self._llm_usage_totals,
                result,
                label,
            )
            output = result.final_output
            self.logger.debug(
                f"[LLM Output] {usage_suffix} result: path={output.final_path}, "
                f"explanation={output.explanation}"
            )
            return output
        except Exception as e:
            recovered = recover_worker_path_from_agent_error(e)
            if recovered is not None:
                self.logger.warning(
                    f"[JSON Recovery] {usage_suffix}: parsed WorkerPath from non-JSON model output"
                )
                self.logger.debug(
                    f"[LLM Output] {usage_suffix} recovered: path={recovered.final_path}, "
                    f"explanation={recovered.explanation}"
                )
                return recovered
            self.logger.error(f"{usage_suffix} error: {e}")
            return None

    # ── Negotiation (Algorithm 3 participant side) ────────────────────────

    async def evaluate_reroute(
        self,
        proposed_route: List,
        incentive: str = "",
        partner_feedback: str = "",
    ) -> Tuple[bool, str]:
        """
        PA_Feedback: evaluate a reroute proposal, return (agreement, feedback).
        Implements the participant side of Algorithm 3.
        """
        # First check feasibility (incl. scenario constraints: blocked / required visits / speed reduction)
        check = check_path_feasibility(
            proposed_route, self.worker_data,
            st_grid_size=self.task_settings['st_grid_size'],
            blocked_area=self.blocked_area,
            visited_area=self.visited_area,
            speed_reduction_ratio=self.speed_reduction_ratio,
        )
        if not check['feasible']:
            return False, f"Path infeasible: {check['info']}"

        prompt = NEGOTIATE_PROMPT.format(
            instructions=self.negotiation_instructions or "None.",
            proposed_route=proposed_route,
            original_route=self.worker_path.final_path,
            worker_profile=self.get_profile_str(),
            incentive=incentive or "Standard compensation for route adjustment.",
            partner_feedback=partner_feedback or "No prior feedback.",
        )

        try:
            self.logger.debug(f"[LLM Input] negotiate prompt:\n{prompt}")
            result = await Runner.run(self.nego_agent, prompt)
            record_run_result_usage(
                self.logger,
                self._llm_usage_totals,
                result,
                f"participant_{self.worker_id}.negotiate_reroute",
            )
            response: AgreementResponse = result.final_output
            self.logger.debug(f"[LLM Output] negotiate result: agreement={response.agreement}, feedback={response.feedback}")
            return response.agreement, response.feedback
        except Exception as e:
            self.logger.error(f"Negotiation error: {e}")
            return False, f"Negotiation error: {e}"

    # ── Shortest path solver ──────────────────────────────────────────────

    def shortest_path_generation(self) -> List[List[Tuple]]:
        """BFS shortest path from origin to destination."""
        N, M, T = self.task_settings['st_grid_size']
        origin, dest, t_dep, t_arr, speed = self.worker_data
        ox, oy = origin
        dx, dy = dest
        dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        blocked = {(int(x), int(y)) for x, y in self.blocked_area}
        if blocked and ((ox, oy) in blocked or (dx, dy) in blocked):
            return []

        K = int((t_arr - t_dep) * speed)
        base_dist = abs(ox - dx) + abs(oy - dy)
        if base_dist > K:
            return []

        q = deque([(ox, oy, 0, [(ox, oy, int(t_dep))])])
        visited = {(ox, oy): 0}
        results = []
        min_steps = None

        while q:
            x, y, step, path = q.popleft()
            if (x, y) == (dx, dy):
                if min_steps is None:
                    min_steps = step
                    results.append(path)
                elif step == min_steps:
                    results.append(path)
                else:
                    break
                continue
            if step >= K:
                continue

            next_t = int(t_dep + (step + 1) / speed)
            for ax, ay in dirs:
                nx, ny = x + ax, y + ay
                if 0 <= nx < N and 0 <= ny < M:
                    if blocked and (nx, ny) in blocked:
                        continue
                    if (nx, ny) in visited and visited[(nx, ny)] <= step + 1:
                        continue
                    visited[(nx, ny)] = step + 1
                    q.append((nx, ny, step + 1, path + [(nx, ny, next_t)]))

            q.append((x, y, step + 1, path + [(x, y, next_t)]))

        return results

    def _pad_path(self, path: List) -> List:
        """Pad path to fill remaining time by staying in place at destination."""
        if not path:
            return path
        origin, dest, t_dep, t_arr, speed = self.worker_data
        while int(path[-1][2]) < int(t_arr):
            new_t = int(path[-1][2]) + 1
            path.append((path[-1][0], path[-1][1], new_t))
        return path
