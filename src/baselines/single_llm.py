"""
Uses a single LLM Agent to solve the worker selection and route planning problem.
Agent has access to tools for:
- Querying participant profiles and constraints
- Accessing geospatial attributes (land-use, crime, economic proxy, ...)
- Checking path feasibility
- Viewing coverage state

Supports iterative refinement with validation loop.
"""

import json
import logging
import os
import numpy as np
import asyncio
from typing import List, Tuple, Dict, Any, Optional
from pathlib import Path

from agents import Agent, Runner, function_tool
from src.llm_model import create_chat_completions_model
from agents.exceptions import MaxTurnsExceeded
from openai import AsyncOpenAI

from agents import set_tracing_disabled
set_tracing_disabled(True)

from src.baselines.entropy import compute_hierarchical_entropy
from src.core.alignment import cellwise_preference_match
from src.utils import setup_logger
from src.llm_usage_stats import (
    model_settings_with_optional_usage,
    record_run_result_usage,
    accumulate_run_usage_from_agents_exception,
    log_llm_run_snapshot,
    log_llm_usage_totals,
)
import pandas as pd

Worker = Tuple[int, Tuple[int, int], Tuple[int, int], int, int, float]


class SingleLLMBaseline:
    """Single LLM Agent baseline solver."""

    def __init__(self, task_settings: Dict, worker_infos: List[Worker],
                 worker_profiles: Optional[Dict] = None,
                 geo_attributes: Optional[Dict] = None,
                 geo_attr_df: Optional[pd.DataFrame] = None,
                 llm_config: Optional[Dict] = None,
                 lambda_satisfaction: float = 0.5,
                 enable_fairness: bool = False,
                 selection_history: Optional[Dict] = None,
                 beta_fairness: float = 0.5,
                 log_dir: Optional[str] = None):
        """
        Initialize SingleLLM baseline.

        Args:
            task_settings: Grid size, budget, etc.
            worker_infos: List of worker tuples (id, start, end, t_start, t_end, speed)
            worker_profiles: Dict of worker profiles (optional)
            geo_attributes: Dict of geospatial attributes per grid cell (optional)
            geo_attr_df: DataFrame of geospatial attributes (for satisfaction calculation)
            llm_config: LLM config (model, api_key, base_url, etc.)
            lambda_satisfaction: Weight for satisfaction in combined objective (0-1)
                0 = only coverage, 1 = only satisfaction, 0.5 = balanced
            enable_fairness: Whether to consider fairness in worker selection (default False)
            selection_history: Dict tracking how many times each worker was selected
            beta_fairness: Weight for fairness in combined score when enable_fairness=True (0-1)
                0 = only coverage, 1 = only fairness, 0.5 = balanced
            log_dir: Directory to save LLM logs (optional)
        """
        self.task_settings = task_settings
        self.worker_infos = {w[0]: w for w in worker_infos}
        self.worker_profiles = worker_profiles or {}
        self.geo_attributes = geo_attributes or {}
        self.geo_attr_df = geo_attr_df  # For alignment calculation
        self.llm_config = llm_config or {}
        self.lambda_satisfaction = lambda_satisfaction
        self.enable_fairness = enable_fairness
        self.selection_history = selection_history or {}  # {worker_id: count}
        self.beta_fairness = beta_fairness

        self.grid_size = task_settings['st_grid_size']
        self.total_budget = task_settings['total_budget']
        self.cost_per_step = task_settings['reward_per_step']

        # Logging setup
        self.log_dir = log_dir
        self.logger = setup_logger(
            name=f"SingleLLM_{id(self)}",
            output_path=log_dir,
            level=logging.INFO,
        )
        self.llm_log = []  # Store detailed LLM interactions

        # Coverage tracking
        self.coverage_matrix = np.zeros(self.grid_size, dtype=int)
        self.selected_workers = []
        self.worker_paths = {}
        self.total_cost = 0.0

        # Satisfaction tracking
        self.worker_satisfactions = {}  # wid -> satisfaction score
        self.avg_satisfaction = 0.0

        # Fairness tracking
        self.worker_fairness_scores = {}  # wid -> fairness score (1/(1+h_u))
        self.avg_fairness_score = 0.0

        # Granularity params for entropy
        kx = int(np.log2(self.grid_size[0]))
        ky = int(np.log2(self.grid_size[1]))
        kt = int(np.log2(self.grid_size[2]))
        self.gran_params = [
            (2**i, 2**j, 2**t)
            for i, j, t in zip(range(1, kx+1), range(1, ky+1), range(1, kt+1))
        ]

        # Iteration state
        self.iteration_count = 0
        self.max_iterations = 5
        self.iteration_history = []

        self._llm_usage_totals: Dict[str, int] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "api_calls": 0,
        }

        # Initialize LLM config only
        self._init_llm()

    
    def _init_llm(self):
        """Initialize LLM config only.

        IMPORTANT:
        Do not create AsyncOpenAI here. The async client should be created and
        closed inside the same running event loop to avoid:
            RuntimeError: Event loop is closed
        during background connection cleanup.
        """
        self.model_name = self.llm_config['model']
        self.temperature = self.llm_config.get('temperature', 0.7)
        self.max_tokens = self.llm_config.get('max_tokens', 2048)
        self.openai_client = None

    async def _ensure_openai_client(self):
        """Create AsyncOpenAI client inside the active event loop."""
        if self.openai_client is None:
            self.openai_client = AsyncOpenAI(
                api_key=self.llm_config['api_key'],
                base_url=self.llm_config['base_url']
            )

    async def _close_openai_client(self):
        """Close AsyncOpenAI client before the event loop exits.

        This prevents httpx/httpcore cleanup tasks from trying to run after
        asyncio.run() has already closed the loop.
        """
        client = getattr(self, "openai_client", None)
        if client is None:
            return

        try:
            # Preferred path if supported by the installed SDK version.
            if hasattr(client, "close"):
                await client.close()
            # Fallback for versions exposing the underlying httpx client only.
            elif hasattr(client, "_client") and hasattr(client._client, "aclose"):
                await client._client.aclose()
        except RuntimeError as e:
            # Cleanup-stage RuntimeError should not crash the main pipeline.
            self.logger.warning(f"RuntimeError while closing AsyncOpenAI client: {e}")
        except Exception as e:
            self.logger.warning(f"Failed to close AsyncOpenAI client cleanly: {e}")
        finally:
            self.openai_client = None

    def estimate_worker_cost(self, worker: Worker) -> float:
        """Estimate cost for a worker based on sensing time."""
        wid, start, end, t_start, t_end, speed = worker
        min_travel_time = self._manhattan_dist(start, end) / speed
        available_time = t_end - t_start
        sensing_time = max(0, available_time - min_travel_time)
        return sensing_time * self.cost_per_step

    @staticmethod
    def _manhattan_dist(p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
        """Manhattan distance."""
        return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

    def _get_worker_list_summary(self) -> str:
        """Generate summary of available workers."""
        summary = "Available workers:\n"
        for i, (worker_id, worker) in enumerate(self.worker_infos.items()):
            if worker_id in self.selected_workers:
                continue
            _, start, end, t_start, t_end, speed = worker
            cost = self.estimate_worker_cost(worker)
            profile = self.worker_profiles.get(worker_id, {})
            pref_type = profile.get('type', 'unknown')
            summary += f"  {i+1}. Worker {worker_id}: {start}->{end}, time {t_start}-{t_end}, speed {speed}, cost {cost:.1f}, profile: {pref_type}\n"
        return summary

    def _get_coverage_state(self) -> str:
        """Get current coverage state with detailed budget info."""
        Q, E, obj = compute_hierarchical_entropy(self.coverage_matrix, self.gran_params)
        budget_remaining = self.total_budget - self.total_cost
        budget_pct = (self.total_cost / self.total_budget * 100) if self.total_budget > 0 else 0

        state = (f"Q={Q}, Entropy={E:.3f}, Obj={obj:.3f}, "
                 f"Satisfaction={self.avg_satisfaction:.3f}, "
                 f"Budget={self.total_cost:.1f}/{self.total_budget:.1f} "
                 f"({budget_pct:.0f}% used, {budget_remaining:.1f} remaining)")
        if self.enable_fairness:
            state += f", Fairness={self.avg_fairness_score:.3f}"
        return state

    def _path_to_cells(self, path: List[List[int]]) -> set:
        """Convert path to set of grid cells."""
        return set((p[0], p[1], p[2]) for p in path)

    def _calculate_path_satisfaction(self, wid: Any, path: List[List[int]]) -> float:
        """Calculate satisfaction score for a path.

        Uses JS divergence between worker preferences and geospatial attributes
        along the path. Returns 0 if geo_attr_df not available.
        """
        if self.geo_attr_df is None or wid not in self.worker_profiles:
            return 0.0

        profile = self.worker_profiles[wid]
        if 'preferences' not in profile:
            return 0.0

        try:
            satisfaction = cellwise_preference_match(
                self.geo_attr_df,
                [(p[0], p[1], p[2]) for p in path],
                profile['preferences'],
                method='js'
            )
            return float(satisfaction)
        except Exception as e:
            print(f"Warning: Failed to calculate satisfaction for {wid}: {e}")
            return 0.0

    def _update_satisfaction_metrics(self):
        """Update satisfaction metrics for current solution."""
        self.worker_satisfactions = {}
        for wid in self.selected_workers:
            if wid in self.worker_paths:
                sat = self._calculate_path_satisfaction(wid, self.worker_paths[wid])
                self.worker_satisfactions[wid] = sat

        if self.worker_satisfactions:
            self.avg_satisfaction = float(np.mean(list(self.worker_satisfactions.values())))
        else:
            self.avg_satisfaction = 0.0

        # Update fairness metrics if enabled
        if self.enable_fairness:
            self._update_fairness_metrics()

    def _update_fairness_metrics(self):
        """Update fairness metrics for current solution.

        Fairness gain = 1/(1+h_u) where h_u is selection history count.
        """
        self.worker_fairness_scores = {}
        for wid in self.selected_workers:
            history_count = self.selection_history.get(wid, 0)
            fairness_score = 1.0 / (1.0 + history_count)
            self.worker_fairness_scores[wid] = fairness_score

        if self.worker_fairness_scores:
            self.avg_fairness_score = float(np.mean(list(self.worker_fairness_scores.values())))
        else:
            self.avg_fairness_score = 0.0

    def _compute_combined_objective(self) -> float:
        """Compute combined objective: coverage + satisfaction."""
        _Q, _E, coverage_obj = compute_hierarchical_entropy(self.coverage_matrix, self.gran_params)

        if self.worker_satisfactions:
            satisfaction_obj = self.avg_satisfaction
        else:
            satisfaction_obj = 0.0

        # Combine objectives: λ * satisfaction + (1-λ) * coverage
        combined = self.lambda_satisfaction * satisfaction_obj + (1 - self.lambda_satisfaction) * coverage_obj

        return combined

    async def solve(self) -> Dict[str, Any]:
        """
        Run the single LLM baseline solver.

        Returns:
            Solution dict with selected_workers, worker_paths, etc.
        """
        await self._ensure_openai_client()

        self._llm_usage_totals = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "api_calls": 0,
        }

        try:
            # ── Build tools as closures (captures self) ──────────────────────────

            baseline = self  # capture for closures

            @function_tool
            def get_worker_info(worker_id: str) -> str:
                """Query information about a specific worker including profile, route, cost."""
                if worker_id not in baseline.worker_infos:
                    return f"Worker {worker_id} not found. Available: {list(baseline.worker_infos.keys())}"
                worker = baseline.worker_infos[worker_id]
                _, start, end, t_start, t_end, speed = worker
                cost = baseline.estimate_worker_cost(worker)
                profile = baseline.worker_profiles.get(worker_id, {})
                info = (f"Worker {worker_id}:\n"
                        f"- Route: {start} -> {end}\n"
                        f"- Time: {t_start} - {t_end}\n"
                        f"- Speed: {speed} grids/step\n"
                        f"- Estimated cost: {cost:.1f}\n"
                        f"- Profile: {json.dumps(profile, default=str)}")
                if baseline.enable_fairness:
                    hc = baseline.selection_history.get(worker_id, 0)
                    info += f"\n- Prior selections: {hc}, Fairness score: {1.0/(1.0+hc):.3f}"
                baseline._log_interaction({'type': 'tool_call', 'iteration': baseline.iteration_count,
                                           'tool_name': 'get_worker_info', 'tool_arguments': worker_id})
                return info

            @function_tool
            def query_geo_attributes(x: int, y: int) -> str:
                """Query geospatial attributes (land-use, crime, economic_proxy_score) for grid cell (x, y)."""
                if not (0 <= x < baseline.grid_size[0] and 0 <= y < baseline.grid_size[1]):
                    return f"Cell ({x}, {y}) out of bounds"
                key = f"{x},{y}"
                attrs = dict(baseline.geo_attributes.get(key, {}))
                if not attrs and baseline.geo_attr_df is not None and not baseline.geo_attr_df.empty:
                    try:
                        cell = baseline.geo_attr_df.at[x, y]
                        if isinstance(cell, dict):
                            attrs = dict(cell)
                    except Exception:
                        pass
                baseline._log_interaction({'type': 'tool_call', 'iteration': baseline.iteration_count,
                                           'tool_name': 'query_geo_attributes', 'tool_arguments': f"({x},{y})"})
                return f"Cell ({x}, {y}) attributes: {attrs}"

            @function_tool
            def check_feasibility(worker_id: str, path_json: str) -> str:
                """Check if a path is feasible for a worker.

                Args:
                    worker_id: Worker ID
                    path_json: JSON string of path: [[x,y,t], ...]
                """
                try:
                    path = json.loads(path_json)
                except json.JSONDecodeError:
                    return "ERROR: Invalid JSON format for path"
                is_valid = baseline._validate_path(worker_id, path)
                baseline._log_interaction({'type': 'tool_call', 'iteration': baseline.iteration_count,
                                           'tool_name': 'check_feasibility', 'tool_arguments': f"{worker_id}"})
                if is_valid:
                    return f"Path for {worker_id} is VALID ({len(path)} steps)"
                return f"Path for {worker_id} is INVALID (violates constraints)"

            @function_tool
            def get_coverage_state() -> str:
                """Get current coverage state including objective, satisfaction, budget."""
                baseline._log_interaction({'type': 'tool_call', 'iteration': baseline.iteration_count,
                                           'tool_name': 'get_coverage_state', 'tool_arguments': ''})
                return baseline._get_coverage_state()

            @function_tool
            def query_path_satisfaction(worker_id: str, path_json: str) -> str:
                """Query satisfaction score for a proposed path.

                Args:
                    worker_id: Worker ID
                    path_json: JSON string of path: [[x,y,t], [x,y,t], ...]
                """
                try:
                    path = json.loads(path_json)
                except json.JSONDecodeError:
                    return "ERROR: Invalid JSON format for path"
                if worker_id not in baseline.worker_infos:
                    return f"ERROR: Worker {worker_id} not found"
                if baseline.geo_attr_df is None:
                    return "WARNING: Geographic attributes not available"
                satisfaction = baseline._calculate_path_satisfaction(worker_id, path)
                profile = baseline.worker_profiles.get(worker_id, {})
                pref_type = profile.get('type', 'unknown')
                baseline._log_interaction({'type': 'tool_call', 'iteration': baseline.iteration_count,
                                           'tool_name': 'query_path_satisfaction',
                                           'tool_arguments': f"{worker_id}, satisfaction={satisfaction:.3f}"})
                return f"Worker {worker_id} ({pref_type}) - Path Satisfaction: {satisfaction:.3f} (0=poor, 1=excellent)"

            @function_tool
            def propose_solution(selected_workers_json: str, worker_paths_json: str) -> str:
                """Propose a solution with worker selection and paths. Call this when you have a complete plan.

                Args:
                    selected_workers_json: JSON array of selected worker IDs, e.g. ["w1", "w2"]
                    worker_paths_json: JSON object mapping worker ID to path, e.g. {"w1": [[x,y,t], ...]}
                """
                try:
                    selected_workers = json.loads(selected_workers_json)
                    worker_paths = json.loads(worker_paths_json)
                except json.JSONDecodeError as e:
                    return f"ERROR: Invalid JSON: {e}"

                baseline._log_interaction({
                    'type': 'solution_proposed', 'iteration': baseline.iteration_count,
                    'solution': {'selected_workers': selected_workers, 'worker_paths': list(worker_paths.keys())}
                })

                # Apply solution
                applied = []
                for wid in selected_workers:
                    if wid in baseline.selected_workers:
                        continue
                    if wid not in baseline.worker_infos:
                        continue
                    worker = baseline.worker_infos[wid]
                    cost = baseline.estimate_worker_cost(worker)
                    if baseline.total_cost + cost > baseline.total_budget:
                        continue
                    if wid in worker_paths:
                        path = worker_paths[wid]
                        if baseline._validate_path(wid, path):
                            baseline.selected_workers.append(wid)
                            baseline.worker_paths[wid] = path
                            baseline._update_coverage(path)
                            baseline.total_cost += cost
                            applied.append(wid)

                baseline._update_satisfaction_metrics()
                state = baseline._get_coverage_state()
                return f"Applied {len(applied)} workers: {applied}. Current state: {state}"

            tools = [get_worker_info, query_geo_attributes, check_feasibility,
                     get_coverage_state, query_path_satisfaction, propose_solution]

            # ── Build system prompt ──────────────────────────────────────────────

            system_prompt = f"""You are an urban sensing task scheduler. Your goal is to MAXIMIZE task completion by:
1. Using as much of the budget as possible without exceeding it
2. Selecting workers to maximize spatial-temporal coverage
3. Balancing worker satisfaction with coverage gains

Grid: {self.grid_size[0]}x{self.grid_size[1]} space, {self.grid_size[2]} time steps
Total Budget: {self.total_budget}
Cost per unit time: {self.cost_per_step}

GREEDY STRATEGY (use this approach):
- Start with available workers
- Evaluate each worker's coverage gain, cost, and satisfaction impact
- Add workers one by one, prioritizing those with good coverage-to-cost ratio
- Keep adding workers until no more can fit in the remaining budget
- DO NOT stop early — use as much budget as possible

You have tools to:
1. get_worker_info — query a worker's profile, route, cost estimate
2. query_geo_attributes — check land-use / crime / economic_proxy_score for a grid cell
3. check_feasibility — verify if a planned path is valid (pass as JSON: [[x,y,t], ...])
4. get_coverage_state — see current coverage, satisfaction, budget remaining
5. query_path_satisfaction — score how well a path matches a worker's preferences
6. propose_solution — submit your worker selection and paths (triggers application and feedback)

Constraints:
- Each worker starts at origin at t_start, must reach destination by t_end
- Can move at most 'speed' Manhattan distance per time step
- All coordinates within [0, {self.grid_size[0]}) x [0, {self.grid_size[1]}), time [0, {self.grid_size[2]})
- CRITICAL: Do not exceed total budget of {self.total_budget}

Decision Process:
1. Query info on all workers: cost, routes, profiles
2. For each iteration, propose the next best worker to add
3. Design feasible paths that match preferences when possible
4. Use propose_solution to apply decisions and get feedback on current state
5. Based on feedback, decide whether to add more workers or refine existing paths
6. Repeat until budget is exhausted or coverage is sufficient

FORMAT FOR propose_solution TOOL:
When calling propose_solution, provide:
- selected_workers_json: JSON array of worker IDs, e.g. ["worker_0", "worker_1"]
- worker_paths_json: JSON object with paths for EACH selected worker:
  {{
    "worker_0": [[x1, y1, t1], [x2, y2, t2], [x3, y3, t3], ...],
    "worker_1": [[x1, y1, t1], [x2, y2, t2], ...]
  }}

  Path format:
  - Each point is [x-coordinate, y-coordinate, time-step]
  - Path must start at worker's origin at t_start
  - Path must end at worker's destination at t_end
  - Each time step moves at most 'speed' Manhattan distance"""

            self._log_interaction({'type': 'system_prompt', 'content': system_prompt})
            self.logger.info(f"System prompt set. Grid: {self.grid_size}, Budget: {self.total_budget}")

            # ── Create agent ─────────────────────────────────────────────────────

            agent = Agent(
                name="single_llm_solver",
                model=create_chat_completions_model(
                    model=self.model_name,
                    openai_client=self.openai_client,
                ),
                instructions=system_prompt,
                tools=tools,
                model_settings=model_settings_with_optional_usage(
                    model_name=self.model_name,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                ),
            )

            # ── Iterative solving loop ───────────────────────────────────────────

            for iter_num in range(self.max_iterations):
                self.iteration_count = iter_num + 1

                coverage_state = self._get_coverage_state()
                print(f"\n[Iteration {self.iteration_count}] Current state: {coverage_state}")
                self.logger.info(f"Iteration {self.iteration_count} starting. State: {coverage_state}")

                prompt = self._build_iteration_prompt(iter_num)

                self._log_interaction({
                    'type': 'iteration_prompt',
                    'iteration': self.iteration_count,
                    'content': prompt
                })

                try:
                    result = await Runner.run(agent, prompt, max_turns=20)

                    record_run_result_usage(
                        self.logger,
                        self._llm_usage_totals,
                        result,
                        f"SingleLLM.iteration_{self.iteration_count}",
                    )

                    # Log final output
                    response_text = str(result.final_output) if result.final_output else ""
                    self._log_interaction({
                        'type': 'agent_response',
                        'iteration': self.iteration_count,
                        'content': response_text
                    })
                    self.logger.info(f"Iteration {self.iteration_count} done. Response length: {len(response_text)}")

                    # Log iteration state
                    self._log_interaction({
                        'type': 'iteration_state',
                        'iteration': self.iteration_count,
                        'coverage_state': self._get_coverage_state(),
                        'selected_workers': list(self.selected_workers),
                        'total_cost': self.total_cost,
                        'avg_satisfaction': self.avg_satisfaction,
                        'avg_fairness_score': self.avg_fairness_score if self.enable_fairness else None,
                    })

                    self.iteration_history.append({
                        'iteration': self.iteration_count,
                        'status': 'ok',
                        'selected_workers': list(self.selected_workers),
                    })

                    if self._is_solution_complete():
                        print(f"[Iteration {self.iteration_count}] Solution found!")
                        self.logger.info(f"Solution complete at iteration {self.iteration_count}")
                        break

                except MaxTurnsExceeded as e:
                    snap = accumulate_run_usage_from_agents_exception(self._llm_usage_totals, e)
                    if snap:
                        log_llm_run_snapshot(
                            self.logger,
                            f"SingleLLM.iteration_{self.iteration_count} (MaxTurnsExceeded)",
                            snap,
                            level=logging.WARNING,
                        )
                    error_msg = f"Max turns exceeded (current selection: {len(self.selected_workers)} workers, cost: {self.total_cost:.2f}/{self.total_budget:.2f})"
                    print(f"[Iteration {self.iteration_count}] {error_msg}")
                    self.logger.warning(f"Iteration {self.iteration_count}: {error_msg}")
                    self._log_interaction({
                        'type': 'max_turns_exceeded',
                        'iteration': self.iteration_count,
                        'message': error_msg,
                        'selected_workers': len(self.selected_workers),
                        'total_cost': self.total_cost,
                    })
                    self.iteration_history.append({
                        'iteration': self.iteration_count,
                        'status': 'max_turns_exceeded',
                        'message': error_msg,
                        'selected_workers': list(self.selected_workers),
                    })
                    # Use current selection and continue - don't break, let it try next iteration if budget allows
                    print(f"[Iteration {self.iteration_count}] Using current selection ({len(self.selected_workers)} workers)")

                except Exception as e:
                    snap = accumulate_run_usage_from_agents_exception(self._llm_usage_totals, e)
                    if snap:
                        log_llm_run_snapshot(
                            self.logger,
                            f"SingleLLM.iteration_{self.iteration_count} (exception)",
                            snap,
                            level=logging.ERROR,
                        )
                    error_msg = str(e)
                    print(f"[Iteration {self.iteration_count}] Error: {error_msg}")
                    self.logger.error(f"Iteration {self.iteration_count} error: {error_msg}", exc_info=True)
                    self._log_interaction({
                        'type': 'error',
                        'iteration': self.iteration_count,
                        'message': error_msg
                    })
                    self.iteration_history.append({
                        'iteration': self.iteration_count,
                        'status': 'error',
                        'message': error_msg
                    })

            # Save logs to files
            log_llm_usage_totals(self.logger, "SingleLLM solve() cumulative Runner usage", self._llm_usage_totals)
            self._save_logs()

            return self._build_result()

        finally:
            self.logger.info("Closing AsyncOpenAI client...")
            await self._close_openai_client()
            self.logger.info("AsyncOpenAI client closed.")

    def _build_iteration_prompt(self, iter_num: int) -> str:
        """Build prompt for current iteration."""
        coverage_info = self._get_coverage_state()
        workers_info = self._get_worker_list_summary()

        # Calculate budget remaining and utilization
        budget_remaining = self.total_budget - self.total_cost
        budget_used_pct = (self.total_cost / self.total_budget * 100) if self.total_budget > 0 else 0

        # Add satisfaction details
        satisfaction_details = ""
        if self.worker_satisfactions:
            satisfaction_details = "\nCurrent Path Satisfaction Scores:\n"
            for wid, sat in self.worker_satisfactions.items():
                satisfaction_details += f"  Worker {wid}: {sat:.3f}\n"

        # Add fairness details if enabled
        fairness_details = ""
        if self.enable_fairness and self.worker_fairness_scores:
            fairness_details = "\nWorker Fairness Scores (based on prior selection history):\n"
            for wid, fair_score in self.worker_fairness_scores.items():
                history_count = self.selection_history.get(wid, 0)
                fairness_details += f"  Worker {wid}: fairness={fair_score:.3f} (selected {history_count} times)\n"

        if iter_num == 0:
            return f"""ITERATION {iter_num + 1}: Initial worker selection using GREEDY STRATEGY.

Current State:
- Coverage: {coverage_info}
- Budget Status: {self.total_cost:.1f}/{self.total_budget:.1f} used ({budget_used_pct:.1f}%)
- Budget Remaining: {budget_remaining:.1f}
{satisfaction_details}{fairness_details}

Available Workers (not yet selected):
{workers_info}

GREEDY ALGORITHM - Follow these steps:
1. First, query get_worker_info on all available workers to understand their costs
2. Rank workers by coverage-to-cost ratio (prioritize efficient workers)
3. Start with the most efficient worker
4. Design a feasible path that respects constraints AND matches preferences when possible
5. Check path feasibility using check_feasibility tool
6. Evaluate satisfaction using query_path_satisfaction
7. Use propose_solution to add this worker
8. Based on feedback, continue adding more workers with remaining budget

KEY GOAL: Use as much budget as possible - try to add multiple workers, not just one!
Start with the first promising worker based on coverage potential and preference match."""
        else:
            num_unselected = len([w for w in self.worker_infos if w not in self.selected_workers])
            prompt = f"""ITERATION {iter_num + 1}: Continue GREEDY selection.

Current State:
- Coverage: {coverage_info}
- Budget Status: {self.total_cost:.1f}/{self.total_budget:.1f} used ({budget_used_pct:.1f}%)
- Budget Remaining: {budget_remaining:.1f}
- Selected Workers: {len(self.selected_workers)} / {len(self.worker_infos)}
- Unselected Workers: {num_unselected}
{satisfaction_details}{fairness_details}

Unselected Workers Available:
{workers_info}

IMPORTANT REMINDERS:
- You have ${budget_remaining:.1f} budget left - this is a good opportunity to add MORE workers!
- Try to use the remaining budget efficiently
- Each new worker adds coverage and satisfaction (if path matches preferences)
- DO NOT leave budget unused - your goal is to maximize resource utilization

NEXT STEPS:
1. Review remaining budget: {budget_remaining:.1f}
2. Look at unselected workers and their costs
3. Select the next best worker(s) that fit in the budget
4. Design paths and check feasibility
5. Use propose_solution to add them
6. Continue until no more workers can fit"""

            if num_unselected == 0:
                prompt += "\n\nNote: All workers have been selected or exhausted. Solution is complete."

            return prompt

    async def _apply_solution(self, solution: Dict[str, Any]):
        """Apply proposed solution and validate."""
        new_workers = solution.get('selected_workers', [])
        new_paths = solution.get('worker_paths', {})

        for wid in new_workers:
            if wid not in self.selected_workers:
                if wid not in self.worker_infos:
                    continue
                worker = self.worker_infos[wid]
                cost = self.estimate_worker_cost(worker)

                if self.total_cost + cost <= self.total_budget:
                    self.selected_workers.append(wid)

                    # Validate path feasibility
                    if wid in new_paths:
                        path = new_paths[wid]
                        if self._validate_path(wid, path):
                            self.worker_paths[wid] = path
                            self._update_coverage(path)
                            self.total_cost += cost

        # Update satisfaction metrics after applying solution
        self._update_satisfaction_metrics()

    def _validate_path(self, wid: Any, path: List[List[int]]) -> bool:
        """Validate path feasibility."""
        if wid not in self.worker_infos:
            return False

        worker = self.worker_infos[wid]
        start, end, t_start, t_end, speed = worker[1:]

        # Check start/end
        if not path or path[0][:2] != list(start) or path[-1][:2] != list(end):
            return False

        # Check time constraints
        if path[0][2] != t_start or path[-1][2] != t_end:
            return False

        # Check movement feasibility
        for i in range(len(path) - 1):
            x1, y1, t1 = path[i]
            x2, y2, t2 = path[i + 1]

            dist = abs(x2 - x1) + abs(y2 - y1)
            if dist > speed or t2 != t1 + 1:
                return False

            if not (0 <= x2 < self.grid_size[0] and 0 <= y2 < self.grid_size[1]):
                return False

        return True

    def _update_coverage(self, path: List[List[int]]):
        """Update coverage matrix."""
        for x, y, t in path:
            if 0 <= x < self.grid_size[0] and 0 <= y < self.grid_size[1] and 0 <= t < self.grid_size[2]:
                self.coverage_matrix[x, y, t] = 1

    def _is_solution_complete(self) -> bool:
        """Check if solution is complete (heuristic)."""
        Q, _, _ = compute_hierarchical_entropy(self.coverage_matrix, self.gran_params)
        return Q > self.grid_size[0] * self.grid_size[1] * 0.5  # Cover 50% of cells

    def _log_interaction(self, log_entry: Dict[str, Any]):
        """
        Log an interaction to the internal log.

        Args:
            log_entry: Dictionary with 'type' and other relevant fields
        """
        log_entry['timestamp'] = pd.Timestamp.now().isoformat()
        self.llm_log.append(log_entry)

        # Also log to file logger for debugging
        if log_entry.get('type') == 'agent_response' and log_entry.get('content'):
            self.logger.info(f"LLM Response (iteration {log_entry.get('iteration')}): {log_entry['content'][:200]}...")


    def _save_logs(self):
        """Save comprehensive logs to files."""
        if not self.log_dir:
            return

        log_dir_path = Path(self.log_dir)
        log_dir_path.mkdir(parents=True, exist_ok=True)

        # Save detailed JSON log
        json_log_file = log_dir_path / "llm_interactions.json"
        try:
            with open(json_log_file, 'w', encoding='utf-8') as f:
                json.dump(self.llm_log, f, indent=2, ensure_ascii=False, default=str)
            self.logger.info(f"Saved detailed JSON logs to {json_log_file} ({len(self.llm_log)} entries)")
        except Exception as e:
            self.logger.error(f"Failed to save JSON logs: {e}")

        # Save formatted summary
        summary_file = log_dir_path / "llm_summary.txt"
        try:
            with open(summary_file, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write("SINGLE LLM BASELINE - EXECUTION SUMMARY\n")
                f.write("=" * 80 + "\n\n")

                f.write("TASK SETTINGS\n")
                f.write("-" * 40 + "\n")
                f.write(f"Grid Size: {self.grid_size}\n")
                f.write(f"Total Budget: {self.total_budget}\n")
                f.write(f"Cost per Step: {self.cost_per_step}\n")
                f.write(f"Lambda Satisfaction: {self.lambda_satisfaction}\n")
                f.write(f"Enable Fairness: {self.enable_fairness}\n")
                if self.enable_fairness:
                    f.write(f"Beta Fairness: {self.beta_fairness}\n")
                f.write(f"Max Iterations: {self.max_iterations}\n\n")

                f.write("ITERATIONS LOG\n")
                f.write("-" * 40 + "\n")
                iteration_logs = [log for log in self.llm_log if log.get('type') == 'iteration_state']
                for log_entry in iteration_logs:
                    f.write(f"\nIteration {log_entry.get('iteration', '?')}\n")
                    f.write(f"  Timestamp: {log_entry.get('timestamp', 'N/A')}\n")
                    f.write(f"  Selected Workers: {log_entry.get('selected_workers', [])}\n")
                    f.write(f"  Total Cost: {log_entry.get('total_cost', 0):.2f}\n")
                    f.write(f"  Avg Satisfaction: {log_entry.get('avg_satisfaction', 0):.4f}\n")
                    if self.enable_fairness:
                        f.write(f"  Avg Fairness: {log_entry.get('avg_fairness_score', 0):.4f}\n")
                    f.write(f"  Coverage State: {log_entry.get('coverage_state', 'N/A')}\n")

                # Add LLM responses section
                f.write("\n" + "=" * 80 + "\n")
                f.write("LLM RESPONSES\n")
                f.write("=" * 80 + "\n")
                agent_responses = [log for log in self.llm_log if log.get('type') == 'agent_response']
                if agent_responses:
                    for log_entry in agent_responses:
                        iteration = log_entry.get('iteration', '?')
                        f.write(f"\nIteration {iteration} - Agent Response:\n")
                        f.write("-" * 40 + "\n")
                        content = log_entry.get('content', '')
                        if content:
                            # Limit to first 1000 chars for readability
                            display_content = content[:1000] + "..." if len(content) > 1000 else content
                            f.write(f"{display_content}\n")
                        f.write(f"Full response length: {len(content)} characters\n")
                else:
                    f.write("No agent responses recorded\n")


                f.write("\n" + "=" * 80 + "\n")
                f.write("FINAL RESULT\n")
                f.write("=" * 80 + "\n")
                f.write(f"Selected Workers: {self.selected_workers}\n")
                f.write(f"Total Cost: {self.total_cost:.2f}/{self.total_budget:.2f}\n")
                f.write(f"Average Satisfaction: {self.avg_satisfaction:.4f}\n")
                if self.enable_fairness:
                    f.write(f"Average Fairness: {self.avg_fairness_score:.4f}\n")
                f.write(f"Iterations Completed: {self.iteration_count}\n")

                f.write("\nWORKER PATHS\n")
                f.write("-" * 40 + "\n")
                if self.worker_paths:
                    for worker_id, path in self.worker_paths.items():
                        f.write(f"\nWorker {worker_id}:\n")
                        f.write(f"  Path length: {len(path)} steps\n")
                        f.write(f"  Path: {path}\n")
                else:
                    f.write("No worker paths recorded\n")

            self.logger.info(f"Saved summary logs to {summary_file}")
        except Exception as e:
            self.logger.error(f"Failed to save summary logs: {e}")

    def _build_result(self) -> Dict[str, Any]:
        """Build final result dictionary."""
        Q, E, obj = compute_hierarchical_entropy(self.coverage_matrix, self.gran_params)

        u = self._llm_usage_totals
        result = {
            'selected_workers': self.selected_workers,
            'worker_paths': self.worker_paths,
            'total_cost': self.total_cost,
            'covered_count': Q,
            'entropy': round(E, 3),
            'objective': round(obj, 3),
            'avg_satisfaction': round(self.avg_satisfaction, 4),
            'worker_satisfactions': {str(k): round(v, 4) for k, v in self.worker_satisfactions.items()},
            'llm_log': self.llm_log,  # Include complete LLM interaction log
            'llm_usage': {
                'input_tokens': int(u.get('input_tokens', 0) or 0),
                'output_tokens': int(u.get('output_tokens', 0) or 0),
                'total_tokens': int(u.get('total_tokens', 0) or 0),
                'api_calls': int(u.get('api_calls', 0) or 0),
            },
        }

        # Add fairness metrics if enabled
        if self.enable_fairness:
            result['avg_fairness_score'] = round(self.avg_fairness_score, 4)
            result['worker_fairness_scores'] = {
                str(k): round(v, 4) for k, v in self.worker_fairness_scores.items()
            }
            result['selection_history'] = {
                str(k): self.selection_history.get(k, 0) for k in self.selected_workers
            }

        # Add log file path if logs were saved
        if self.log_dir:
            result['llm_log_file'] = str(Path(self.log_dir) / "llm_interactions.json")
            result['llm_summary_file'] = str(Path(self.log_dir) / "llm_summary.txt")

        return result


def get_single_llm_baseline_solution(task_settings, worker_infos,
                                     worker_profiles=None, geo_attributes=None,
                                     geo_attr_df=None, llm_config=None,
                                     lambda_satisfaction=0.5,
                                     enable_fairness=False,
                                     selection_history=None,
                                     beta_fairness=0.5,
                                     log_dir=None, **kwargs):
    """
    Main function to get Single LLM baseline solution.

    Args:
        task_settings: Task configuration
        worker_infos: List of worker info tuples
        worker_profiles: Worker profiles dict
        geo_attributes: Geographic attributes dict (for tools)
        geo_attr_df: DataFrame of geospatial attributes (for satisfaction calculation)
        llm_config: LLM configuration
        lambda_satisfaction: Weight for satisfaction in objective (0-1, default 0.5)
        enable_fairness: Whether to consider fairness in worker selection (default False)
        selection_history: Dict tracking prior worker selections (optional)
        beta_fairness: Weight for fairness in selection when enable_fairness=True (0-1, default 0.5)
        log_dir: Directory to save LLM logs (optional)
        **kwargs: Additional arguments (unused)

    Returns:
        Solution dict with satisfaction metrics (and fairness metrics if enabled)
    """
    # kwargs is intentionally unused - kept for interface compatibility
    del kwargs

    baseline = SingleLLMBaseline(
        task_settings, worker_infos, worker_profiles, geo_attributes,
        geo_attr_df=geo_attr_df, llm_config=llm_config,
        lambda_satisfaction=lambda_satisfaction,
        enable_fairness=enable_fairness,
        selection_history=selection_history or {},
        beta_fairness=beta_fairness,
        log_dir=log_dir,
    )

    # Run async solver
    solution = asyncio.run(baseline.solve())

    return solution