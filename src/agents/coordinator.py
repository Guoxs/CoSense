"""
Coordinator Agent — OpenAI Agents SDK implementation.

Implements:
- Algorithm 2: Fairness-Aware Participant Selection (normalized Δφ + ΔF with β, ε tie-breaking)
- Algorithm 3: Negotiation-Based Route Refinement (K rounds/pair, N attempts, feedback accumulation)
"""

import os
import json
import logging
import asyncio
import random
import numpy as np
import pandas as pd
from typing import Any, Dict, List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from agents import Agent, Runner
from src.llm_model import create_chat_completions_model
from openai import AsyncOpenAI

from src.agents.participant import ParticipantAgent
from src.agents.json_recovery import recover_path_reroute_plan_from_agent_error
from src.core.models import WorkerPath, PathReroutePlan, Metrics
from src.tools import check_path_feasibility, compute_metrics, compute_cost, draw_solution
from src.utils import setup_logger
from src.llm_usage_stats import (
    model_settings_with_optional_usage,
    record_run_result_usage,
    average_usage_across_agents,
)
from src.core.alignment import batch_worker_match_scores
from src.core.memory import CoverageMemory, BatchMemory
from src.config import build_scenario_constraints, format_instruction_text, get_worker_visited_area


# ── Prompts ──────────────────────────────────────────────────────────────────

REROUTE_SYSTEM_PROMPT = """You are a coordinator agent mediating route refinement in an urban sensing task.

Your goal: propose rerouted paths for two overlapping workers that:
- Reduce spatial overlap between their routes
- Remain feasible (correct start/end, speed, grid bounds)
- Respect each worker's preferences as much as possible
- Honor any task-specific coordinator instructions in the user message
- Never route through blocked cells when the task declares an area_blocked scenario
- Provide incentive messages to encourage acceptance

Keep first waypoint (origin) and last waypoint (destination) fixed for each worker.
Workers whose origin or destination lies in a blocked cell cannot participate.
"""

REROUTE_PROMPT = """Two participants have highly overlapping routes (overlap={overlap:.1%}).

Participant 1 ({wid1}):
  Route: {route1}
  Profile: {profile1}

Participant 2 ({wid2}):
  Route: {route2}
  Profile: {profile2}

Prior feedback from {wid1}: {feedback1}
Prior feedback from {wid2}: {feedback2}

Task constraints:
  Grid: {grid_x}x{grid_y}, {time_steps} time steps
  Worker 1 data: origin={origin1}, dest={dest1}, t_dep={tdep1}, t_arr={tarr1}, speed={speed1}
  Worker 2 data: origin={origin2}, dest={dest2}, t_dep={tdep2}, t_arr={tarr2}, speed={speed2}

!!! Important instructions: {instructions}

{batch_memory_section}

Propose rerouted paths that reduce overlap while respecting preferences.
Include incentive messages tailored to each worker's economic situation.

Return ONLY a single JSON object (no markdown, code fences, or extra text):
{{
  "first_worker_id": "{wid1}",
  "first_rerouted_path": [[x, y, t], ...],
  "second_worker_id": "{wid2}",
  "second_rerouted_path": [[x, y, t], ...],
  "first_incentive": "Incentive message for {wid1}",
  "second_incentive": "Incentive message for {wid2}",
  "explanation": "How the rerouting reduces overlap."
}}
"""

REROUTE_RETRY_PROMPT = """Your previous reroute plan was infeasible:
  {wid1} check: {check1}
  {wid2} check: {check2}

Original paths:
  {wid1}: {orig_path1}
  {wid2}: {orig_path2}

Worker constraints:
  {wid1}: origin={origin1}, dest={dest1}, t=[{tdep1},{tarr1}], speed={speed1}
  {wid2}: origin={origin2}, dest={dest2}, t=[{tdep2},{tarr2}], speed={speed2}

Grid: {grid_x}x{grid_y}, {time_steps} time steps.
!!! Important instructions: {instructions}

Fix the paths. Each must start/end correctly, respect speed limits, stay in grid bounds.
Movement reminder:
- Each consecutive waypoint must be a 4-neighborhood move (Manhattan distance ≤ 1) or stay.
- When speed>1, consecutive waypoints may share the same integer time t (micro-steps), but no more than `speed` micro-steps per t.

Return ONLY a single JSON object (no markdown, code fences, or extra text):
{{
  "first_worker_id": "{wid1}",
  "first_rerouted_path": [[x, y, t], ...],
  "second_worker_id": "{wid2}",
  "second_rerouted_path": [[x, y, t], ...],
  "first_incentive": "Incentive for {wid1}",
  "second_incentive": "Incentive for {wid2}",
  "explanation": "How this fixes the issues."
}}
"""

TIE_BREAK_PROMPT = """You are a fairness-aware assistant for participant selection.

The following candidates are tied under quantitative criteria. All satisfy budget and feasibility.
Select ONE based on fairness/equity principles (prior participation, socioeconomic context).

Candidates:
{candidate_profiles}

Return only the 0-based index of the selected candidate as a single integer.
"""


class CoordinatorAgent:
    def __init__(
        self,
        task_settings: Dict[str, Any],
        worker_infos: Dict[str, List],
        worker_profiles: Dict[str, Any],
        geo_attr_info: pd.DataFrame,
        llm_config: Dict[str, Any],
        algorithm_params: Dict[str, Any],
        logger_path: str = "",
        his_selection_records: Dict[str, int] = None,
        batch_memory: Optional["BatchMemory"] = None,
        batch_query_vector: Optional[np.ndarray] = None,
    ):
        self.task_settings = task_settings
        self.worker_infos = worker_infos
        self.worker_profiles = worker_profiles
        self.geo_attr_info = geo_attr_info
        self.llm_config = llm_config
        self.algorithm_params = algorithm_params
        self.logger_path = logger_path
        self.batch_memory = batch_memory
        self._batch_query_vector = batch_query_vector

        os.makedirs(logger_path, exist_ok=True)

        problem_num = task_settings.get('task_name', 'p0').split("_")[0].split("#")[-1]
        self.logger = setup_logger(
            name=f"coordinator#{problem_num}",
            output_path=logger_path,
            level=logging.INFO,
        )

        # Algorithm parameters
        self.beta = algorithm_params.get('selection_beta', 0.5)
        self.epsilon = algorithm_params.get('selection_epsilon', 1e-3)
        self.max_nego_rounds = algorithm_params.get('max_negotiation_rounds', 5)
        self.max_pair_attempts = algorithm_params.get('max_pair_attempts', 10)
        self.overlap_threshold = algorithm_params.get('overlap_threshold', 1e-3)
        self.parallel_path_collection = bool(algorithm_params.get('parallel_path_collection', False))
        self.enable_preference_aware_routes = bool(
            algorithm_params.get('enable_preference_aware_routes', True)
        )
        self.enable_fairness_selection = bool(
            algorithm_params.get('enable_fairness_selection', True)
        )
        self.enable_negotiation = bool(algorithm_params.get('enable_negotiation', True))
        self.enable_llm_tiebreak = bool(algorithm_params.get('enable_llm_tiebreak', True))
        raw_baseline_paths = algorithm_params.get('baseline_worker_paths') or {}
        self.baseline_worker_paths: Dict[str, List] = {
            str(k): v for k, v in raw_baseline_paths.items()
        }

        # OpenAI Agents SDK
        self.openai_client = AsyncOpenAI(
            base_url=llm_config['base_url'],
            api_key=llm_config['api_key'],
        )
        self.model = create_chat_completions_model(
            model=llm_config['model_name'],
            openai_client=self.openai_client,
        )

        # Reroute agent
        self.reroute_agent = Agent(
            name="coordinator_reroute",
            model=self.model,
            instructions=REROUTE_SYSTEM_PROMPT,
            output_type=PathReroutePlan,
            model_settings=model_settings_with_optional_usage(
                model_name=llm_config.get("model_name"),
                temperature=llm_config.get("temperature", 0.8),
            ),
        )

        # Tie-breaking agent (returns raw text — just an index)
        self.tiebreak_agent = Agent(
            name="coordinator_tiebreak",
            model=self.model,
            instructions="You select one candidate by index based on fairness principles.",
            model_settings=model_settings_with_optional_usage(
                model_name=llm_config.get("model_name"),
                temperature=0.3,
            ),
        )

        # Initialize participant agents
        self.participant_agents: Dict[str, ParticipantAgent] = {}
        for wid, winfo in worker_infos.items():
            try:
                agent = ParticipantAgent(
                    task_settings=task_settings,
                    worker_info=[wid] + winfo,
                    worker_profile=worker_profiles[wid],
                    geo_attr_info=geo_attr_info,
                    llm_config=llm_config,
                    algorithm_params=algorithm_params,
                    logger_path=logger_path,
                )
                self.participant_agents[wid] = agent
            except Exception as e:
                self.logger.error(f"Error init participant {wid}: {e}")

        # Historical selection counts for fairness (persisted across problems)
        if his_selection_records is not None:
            self.his_selection_records = dict(his_selection_records)
            for wid in worker_infos:
                if wid not in self.his_selection_records:
                    self.his_selection_records[wid] = 0
        else:
            self.his_selection_records = {wid: 0 for wid in worker_infos}

        self.worker_solutions: Dict[str, WorkerPath] = {}
        self.best_solution = None
        self.best_metrics = None

        # Scenario hard constraints (set in run() once instruction is known)
        self._scenario_constraints: Dict[str, Any] = {
            "blocked_area": [],
            "visited_area_per_worker": {},
            "speed_reduction_ratio": 1.0,
        }
        # Workers excluded from selection (e.g. origin/dest in blocked_area for area_blocked)
        self._ineligible_workers: set = set()
        self._ineligible_reasons: Dict[str, str] = {}

        ablation_flags = (
            f"preference_routes={self.enable_preference_aware_routes}, "
            f"fairness_selection={self.enable_fairness_selection}, "
            f"llm_tiebreak={self.enable_llm_tiebreak}, "
            f"negotiation={self.enable_negotiation}"
        )
        self.logger.info(
            f"CoordinatorAgent initialized with {len(self.participant_agents)} participants. "
            f"Ablation: {ablation_flags}"
        )

        self._llm_usage_totals: Dict[str, int] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "api_calls": 0,
        }

    def reset_llm_usage_stats(self) -> None:
        self._llm_usage_totals = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "api_calls": 0,
        }

    def _path_valid_for_scenario(self, wid: str, path: List) -> Tuple[bool, str]:
        """
        Validate a path against current scenario hard constraints (blocked cells,
        required mid-path visits, weather speed reduction, grid/time bounds, etc.).
        """
        if not path or len(path) < 2:
            return False, "empty or too short"
        sc = self._scenario_constraints
        r = check_path_feasibility(
            path,
            self.worker_infos[wid],
            st_grid_size=self.task_settings['st_grid_size'],
            blocked_area=sc.get('blocked_area') or [],
            visited_area=get_worker_visited_area(sc, wid),
            speed_reduction_ratio=sc.get('speed_reduction_ratio', 1.0),
        )
        info = (r.get('info') or '').strip()
        return bool(r.get('feasible')), info

    def _worker_endpoints_in_blocked_area(self, wid: str) -> Tuple[bool, str]:
        """True if this worker's fixed origin or destination lies in a blocked cell."""
        blocked = self._scenario_constraints.get("blocked_area") or []
        if not blocked:
            return False, ""
        blocked_set = {(int(c[0]), int(c[1])) for c in blocked}
        info = self.worker_infos.get(wid)
        if not info or len(info) < 2:
            return False, ""
        origin = (int(info[0][0]), int(info[0][1]))
        dest = (int(info[1][0]), int(info[1][1]))
        parts = []
        if origin in blocked_set:
            parts.append(f"origin {origin}")
        if dest in blocked_set:
            parts.append(f"destination {dest}")
        if parts:
            return True, ", ".join(parts) + " in blocked area"
        return False, ""

    def _identify_ineligible_workers(self) -> None:
        """Mark workers that cannot satisfy area_blocked constraints at fixed endpoints."""
        self._ineligible_workers = set()
        self._ineligible_reasons = {}
        for wid in self.participant_agents:
            in_blocked, reason = self._worker_endpoints_in_blocked_area(wid)
            if in_blocked:
                self._ineligible_workers.add(wid)
                self._ineligible_reasons[wid] = reason
        if self._ineligible_workers:
            self.logger.info(
                f"Excluded {len(self._ineligible_workers)} workers from selection — "
                f"endpoint in blocked area: {dict(self._ineligible_reasons)}"
            )

    def _is_worker_selectable(self, wid: str) -> bool:
        return wid not in self._ineligible_workers

    def _all_visit_areas_for_plot(self) -> Optional[List[tuple]]:
        """Flatten per-worker visit_area cells for draw_solution overlay."""
        per_worker = self._scenario_constraints.get("visited_area_per_worker") or {}
        if not per_worker:
            return None
        cells = []
        seen = set()
        for areas in per_worker.values():
            for a in areas or []:
                cell = (int(a[0]), int(a[1]))
                if cell not in seen:
                    seen.add(cell)
                    cells.append(cell)
        return cells or None

    def _mark_ineligible_worker(self, wid: str) -> None:
        reason = self._ineligible_reasons.get(wid, "endpoint in blocked area")
        self.worker_solutions[wid] = WorkerPath(
            final_path=[],
            explanation=f"Excluded from selection: {reason}",
        )
        self.logger.info(f"Worker {wid}: skipped — {reason}")

    # ── Main orchestration ────────────────────────────────────────────────

    async def run(
        self,
        instructions: Optional[str] = None,
        *,
        instruction_type: str = "default",
        instruction_value: Optional[Any] = None,
    ) -> Dict[str, Any]:
        self.logger.info("========== Coordinator started ==========")

        self.reset_llm_usage_stats()
        for _wid, pa in self.participant_agents.items():
            pa.reset_llm_usage_stats()

        # Full coordinator context for negotiation / reroute (all constraints)
        if instructions is not None:
            full_instruction_text = instructions
        else:
            full_instruction_text = format_instruction_text(instruction_type, instruction_value)

        # Hard scenario constraints used by check_path_feasibility / draw_solution
        self._scenario_constraints = build_scenario_constraints(instruction_type, instruction_value)
        self.logger.info(
            f"Scenario constraints: blocked={self._scenario_constraints['blocked_area']}, "
            f"visited_per_worker={self._scenario_constraints['visited_area_per_worker']}, "
            f"speed_ratio={self._scenario_constraints['speed_reduction_ratio']}"
        )
        self._identify_ineligible_workers()

        # Step 1: Publish instructions (per-worker text when templates need worker-specific values)
        if instruction_type == "specific_data_collection":
            for agent in self.participant_agents.values():
                agent.configure_specific_data_collection(instruction_value)

        for wid, agent in self.participant_agents.items():
            if instructions is not None:
                planning_text = instructions
            else:
                planning_text = format_instruction_text(
                    instruction_type, instruction_value, worker_id=wid
                )
            agent.set_instructions(planning_text, negotiation_instructions=full_instruction_text)
            agent.set_scenario_constraints(self._scenario_constraints)

        # Step 2: Collect solutions (parallel)
        await self._collect_solutions()

        # Step 3: Evaluate
        eval_result = self._evaluate_solutions()

        # Step 4: Select within budget (Algorithm 2)
        remaining = self.task_settings['total_budget'] - eval_result['metrics'].cost
        if remaining < 0:
            if self.enable_fairness_selection:
                self.logger.info("Over budget — running fairness-aware selection (Algorithm 2).")
                self.best_solution, self.best_metrics = await self._fairness_selection()
            else:
                self.logger.info(
                    "Over budget — running coverage-only selection (ablation: fairness disabled)."
                )
                self.best_solution, self.best_metrics = await self._coverage_only_selection()
        else:
            self.best_solution = eval_result['worker_paths']
            self.best_metrics = eval_result['metrics']

        # Update history
        for wid in self.best_solution:
            self.his_selection_records[wid] += 1

        # Draw initial solution
        try:
            alignment = 0.0
            if self.geo_attr_info is not None and not self.geo_attr_info.empty:
                try:
                    scores = batch_worker_match_scores(self.geo_attr_info, self.best_solution, self.worker_profiles)
                    alignment = sum(scores.values()) / len(scores) if scores else 0.0
                except Exception:
                    pass

            draw_solution(
                solution={'worker_paths': self.best_solution, 'metrics': self.best_metrics.to_dict(), 'alignment': alignment},
                solution_type='initial',
                st_grid_size=self.task_settings['st_grid_size'],
                save_path=os.path.join(self.logger_path, 'initial_solution.png'),
                blocked_area=self._scenario_constraints.get('blocked_area') or None,
                visited_area=self._all_visit_areas_for_plot(),
            )
        except Exception as e:
            self.logger.warning(f"Draw failed: {e}")

        # Step 5: Negotiation-based refinement (Algorithm 3)
        if self.enable_negotiation:
            self.best_solution, failed_pairs = await self._negotiation_refinement(
                self.best_solution, full_instruction_text
            )
        else:
            self.logger.info("Skipping negotiation (ablation: enable_negotiation=False).")
            failed_pairs = set()

        # Final metrics
        valid_infos = {wid: self.worker_infos[wid] for wid in self.best_solution}
        fm = compute_metrics(self.best_solution, valid_infos, self.task_settings['st_grid_size'])
        fc = compute_cost(self.best_solution, valid_infos, self.task_settings['reward_per_step'])
        self.best_metrics = Metrics(
            covered_count=fm.get('covered_count', 0),
            entropy=round(fm.get('entropy', 0.0), 3),
            objective=round(fm.get('objective', 0.0), 3),
            cost=round(fc.get('cost', 0.0), 1),
        )

        # Draw final solution
        try:
            alignment = 0.0
            if self.geo_attr_info is not None and not self.geo_attr_info.empty:
                try:
                    scores = batch_worker_match_scores(self.geo_attr_info, self.best_solution, self.worker_profiles)
                    alignment = sum(scores.values()) / len(scores) if scores else 0.0
                except Exception:
                    pass

            draw_solution(
                solution={'worker_paths': self.best_solution, 'metrics': self.best_metrics.to_dict(), 'alignment': alignment},
                solution_type='final',
                st_grid_size=self.task_settings['st_grid_size'],
                save_path=os.path.join(self.logger_path, 'final_solution.png'),
                blocked_area=self._scenario_constraints.get('blocked_area') or None,
                visited_area=self._all_visit_areas_for_plot(),
            )
        except Exception as e:
            self.logger.warning(f"Draw failed: {e}")

        self.logger.info("========== Coordinator finished ==========")

        self._log_coordinator_final_solution_and_usage()

        return {
            'worker_paths': self.best_solution,
            'metrics': self.best_metrics.to_dict(),
            'selected_workers': list(self.best_solution.keys()),
            'failed_pairs': list(failed_pairs),
            'his_selection_records': dict(self.his_selection_records),
            'llm_usage': self._build_llm_usage_snapshot(),
        }

    def _build_llm_usage_snapshot(self) -> Dict[str, Any]:
        """JSON-serializable LLM token and API-call totals for batch summaries."""
        keys = ("input_tokens", "output_tokens", "total_tokens", "api_calls")

        def _ints(d: Dict[str, int]) -> Dict[str, int]:
            return {k: int(d.get(k, 0) or 0) for k in keys}

        coordinator = _ints(self._llm_usage_totals)
        per_worker: Dict[str, Dict[str, int]] = {
            str(wid): _ints(pa._llm_usage_totals) for wid, pa in self.participant_agents.items()
        }
        rows = list(per_worker.values())
        participants_sum = {k: sum(r.get(k, 0) for r in rows) for k in keys}
        mean_f = average_usage_across_agents(rows)
        participants_mean = {k: float(mean_f[k]) for k in keys}
        total_all = {k: coordinator[k] + participants_sum[k] for k in keys}

        return {
            "coordinator": coordinator,
            "participants_per_worker": per_worker,
            "participants_sum": participants_sum,
            "participants_mean": participants_mean,
            "total_all_agents": total_all,
        }

    def _log_coordinator_final_solution_and_usage(self) -> None:
        """Log final solution, per-participant summaries (to their log files), and LLM usage aggregates."""
        self.logger.info("========== Coordinator: final solution and LLM usage summary ==========")
        self.logger.info("Final metrics: %s", json.dumps(self.best_metrics.to_dict(), default=str))

        for wid, path in self.best_solution.items():
            raw = json.dumps(path, default=list)
            max_len = 12000
            if len(raw) > max_len:
                raw = raw[:max_len] + "... (truncated)"
            self.logger.info(
                "Final path worker_id=%s waypoint_count=%s path_json=%s",
                wid,
                len(path) if path else 0,
                raw,
            )

        participants = list(self.participant_agents.values())
        participant_usage_rows = [pa._llm_usage_totals for pa in participants]
        avg_u = average_usage_across_agents(participant_usage_rows)
        n_pa = len(participants)
        self.logger.info(
            "Participants LLM usage mean across n=%s agents: "
            "input_tokens=%.4f output_tokens=%.4f total_tokens=%.4f api_calls=%.4f",
            n_pa,
            avg_u["input_tokens"],
            avg_u["output_tokens"],
            avg_u["total_tokens"],
            avg_u["api_calls"],
        )

        ct = self._llm_usage_totals
        self.logger.info(
            "Coordinator LLM usage (tie-break / reroute): input_tokens=%s output_tokens=%s "
            "total_tokens=%s api_calls=%s",
            ct.get("input_tokens", 0),
            ct.get("output_tokens", 0),
            ct.get("total_tokens", 0),
            ct.get("api_calls", 0),
        )

        for wid, pa in self.participant_agents.items():
            pa.log_final_session_summary(
                self.best_solution.get(wid),
                phase="coordinator_run_complete",
            )

        self.logger.info("========== End coordinator final solution and LLM usage summary ==========")

    # ── Solution collection ───────────────────────────────────────────────

    async def _collect_solutions(self):
        """Collect participant paths: baseline-only, sequential with CoverageMemory, or parallel."""
        if not self.enable_preference_aware_routes:
            await self._collect_solutions_from_baseline()
            return
        if self.parallel_path_collection:
            await self._collect_solutions_parallel()
        else:
            await self._collect_solutions_sequential()

    async def _collect_solutions_from_baseline(self) -> None:
        """Ablation: load routes from baseline (e.g. MSA) instead of participant LLM refinement."""
        self.logger.info(
            "=== Collecting routes from baseline (ablation: preference-aware routes disabled) ==="
        )
        if not self.baseline_worker_paths:
            self.logger.warning(
                "enable_preference_aware_routes=False but baseline_worker_paths is empty; "
                "no routes will be assigned."
            )

        coverage_mem = CoverageMemory(self.task_settings['st_grid_size'])
        for wid in self._ineligible_workers:
            self._mark_ineligible_worker(wid)

        for wid in self.participant_agents:
            if not self._is_worker_selectable(wid):
                continue
            path = self.baseline_worker_paths.get(str(wid))
            if not path:
                self.worker_solutions[wid] = WorkerPath(
                    final_path=[],
                    explanation="Not in baseline solution (ablation: baseline routes only)",
                )
                self.logger.info(f"Worker {wid}: not selected by baseline, no route")
                continue
            result = WorkerPath(
                final_path=path,
                explanation="Baseline route (ablation: no LLM preference-aware refinement)",
            )
            self._assign_worker_solution(wid, result, None, coverage_mem, register_path=True)

        self._coverage_memory = coverage_mem
        valid = sum(1 for s in self.worker_solutions.values() if s.final_path)
        self.logger.info(
            f"Loaded {valid}/{len(self.participant_agents)} routes from baseline "
            f"({len(self.baseline_worker_paths)} baseline paths provided)"
        )

    def _assign_worker_solution(
        self,
        wid: str,
        result: Optional[WorkerPath],
        exc: Optional[Exception],
        coverage_mem: CoverageMemory,
        *,
        register_path: bool,
    ) -> None:
        """Store one worker's path outcome and optionally register cells in ``coverage_mem``."""
        if exc is not None:
            self.logger.error(f"Worker {wid} failed: {exc}")
            self.worker_solutions[wid] = WorkerPath(final_path=[], explanation=f"Error: {exc}")
            return

        if not result or not result.final_path:
            self.worker_solutions[wid] = WorkerPath(final_path=[], explanation="Path generation failed")
            self.logger.warning(f"Worker {wid}: empty or failed path")
            return

        ok, feas_info = self._path_valid_for_scenario(wid, result.final_path)
        if ok:
            self.worker_solutions[wid] = result
            self.logger.info(f"Worker {wid}: {len(result.final_path)} waypoints")
            if register_path:
                coverage_mem.register_path(wid, result.final_path)
        else:
            self.worker_solutions[wid] = WorkerPath(
                final_path=[],
                explanation=f"Path failed scenario feasibility: {feas_info or 'unknown'}",
            )
            self.logger.warning(
                f"Worker {wid}: path invalid under scenario constraints ({feas_info})"
            )

    async def _collect_solutions_sequential(self) -> None:
        """
        Collect solutions sequentially with CoverageMemory sharing.
        Each worker receives feedback about which cells have already been covered
        by earlier workers, encouraging complementary coverage.
        """
        self.logger.info("=== Collecting solutions from participants (sequential with coverage sharing) ===")

        coverage_mem = CoverageMemory(self.task_settings['st_grid_size'])

        for wid, agent in self.participant_agents.items():
            if not self._is_worker_selectable(wid):
                self._mark_ineligible_worker(wid)
                continue
            try:
                self.logger.info(f"Generating path for worker {wid} (coverage shared from prior workers)...")

                result = await agent.generate_path_plan(
                    coverage_memory=coverage_mem,
                    batch_memory=self.batch_memory,
                    batch_query_vector=self._batch_query_vector,
                )
                self._assign_worker_solution(wid, result, None, coverage_mem, register_path=True)
            except Exception as e:
                self._assign_worker_solution(wid, None, e, coverage_mem, register_path=False)

        self._coverage_memory = coverage_mem

        valid = sum(1 for s in self.worker_solutions.values() if s.final_path)
        self.logger.info(f"Collected {valid}/{len(self.participant_agents)} valid solutions")
        self.logger.info(
            f"Total coverage: {coverage_mem.covered_count()}/{coverage_mem._total_cells} cells "
            f"({coverage_mem.coverage_fraction():.1%})"
        )

    async def _run_one_path_plan(
        self, wid: str, agent: ParticipantAgent
    ) -> Tuple[str, Optional[WorkerPath], Optional[Exception]]:
        """Run path planning for one worker without shared coverage memory (for parallel collection)."""
        try:
            r = await agent.generate_path_plan(
                coverage_memory=None,
                batch_memory=self.batch_memory,
                batch_query_vector=self._batch_query_vector,
            )
            return wid, r, None
        except Exception as e:
            return wid, None, e

    async def _collect_solutions_parallel(self) -> None:
        """
        Run all participants' path planning concurrently. No CoverageMemory sharing between workers
        during planning; negotiation may still reduce overlap afterward.
        """
        self.logger.info(
            "=== Collecting solutions from participants (parallel, no sequential coverage sharing) ==="
        )

        coverage_mem = CoverageMemory(self.task_settings['st_grid_size'])

        for wid in self._ineligible_workers:
            self._mark_ineligible_worker(wid)

        tasks = [
            self._run_one_path_plan(wid, agent)
            for wid, agent in self.participant_agents.items()
            if self._is_worker_selectable(wid)
        ]
        rows = await asyncio.gather(*tasks)

        for wid, result, exc in rows:
            self._assign_worker_solution(wid, result, exc, coverage_mem, register_path=False)

        for wid, sol in self.worker_solutions.items():
            if sol.final_path:
                ok, _ = self._path_valid_for_scenario(wid, sol.final_path)
                if ok:
                    coverage_mem.register_path(wid, sol.final_path)

        self._coverage_memory = coverage_mem

        valid = sum(1 for s in self.worker_solutions.values() if s.final_path)
        self.logger.info(f"Collected {valid}/{len(self.participant_agents)} valid solutions")
        self.logger.info(
            f"Total coverage: {coverage_mem.covered_count()}/{coverage_mem._total_cells} cells "
            f"({coverage_mem.coverage_fraction():.1%})"
        )

    def _evaluate_solutions(self) -> Dict[str, Any]:
        self.logger.info("=== Evaluating solutions ===")
        paths = {}
        for wid, sol in self.worker_solutions.items():
            if not self._is_worker_selectable(wid):
                self.logger.info(
                    f"Evaluation: excluding worker {wid} — "
                    f"{self._ineligible_reasons.get(wid, 'endpoint in blocked area')}"
                )
                continue
            if not sol.final_path:
                continue
            ok, feas_info = self._path_valid_for_scenario(wid, sol.final_path)
            if ok:
                paths[wid] = sol.final_path
            else:
                self.logger.warning(f"Evaluation: dropping worker {wid} — {feas_info}")

        if not paths:
            return {'metrics': Metrics(), 'worker_paths': {}}

        mr = compute_metrics(paths, self.worker_infos, self.task_settings['st_grid_size'])
        cr = compute_cost(paths, self.worker_infos, self.task_settings.get('reward_per_step', 1.0))

        metrics = Metrics(
            covered_count=mr['covered_count'],
            entropy=round(mr['entropy'], 3),
            objective=round(mr['objective'], 3),
            cost=round(cr['cost'], 1),
        )
        self.logger.info(f"Evaluation: {metrics}")
        return {'metrics': metrics, 'worker_paths': paths}

    # ── Algorithm 2: Budget-Constrained Participant Selection ─────────────

    async def _fairness_selection(self) -> Tuple[Dict[str, List], Metrics]:
        """Algorithm 2 with fairness term (Δφ + ΔF, β, LLM tie-break)."""
        return await self._budget_constrained_selection(use_fairness=True)

    async def _coverage_only_selection(self) -> Tuple[Dict[str, List], Metrics]:
        """Ablation: greedy selection by marginal coverage only (no ΔF / LLM tie-break)."""
        return await self._budget_constrained_selection(use_fairness=False)

    async def _budget_constrained_selection(
        self, *, use_fairness: bool
    ) -> Tuple[Dict[str, List], Metrics]:
        """
        Greedy selection under budget.
        Fairness mode: J(u) = β * Δφ̃ + (1-β) * ΔF̃; ε-ties via LLM or deterministic rule.
        Coverage-only mode: maximize normalized Δφ; ties broken by highest raw Δφ.
        """
        mode_label = "Fairness-Aware" if use_fairness else "Coverage-Only"
        self.logger.info(f"=== Algorithm 2: {mode_label} Selection ===")

        budget = self.task_settings['total_budget']
        cost_per_step = self.task_settings.get('reward_per_step', 1.0)
        st_grid_size = self.task_settings['st_grid_size']

        valid_workers: List[str] = []
        for wid, sol in self.worker_solutions.items():
            if not self._is_worker_selectable(wid):
                self.logger.info(
                    f"Fairness selection: excluding worker {wid} — "
                    f"{self._ineligible_reasons.get(wid, 'endpoint in blocked area')}"
                )
                continue
            if not sol.final_path:
                continue
            ok, feas_info = self._path_valid_for_scenario(wid, sol.final_path)
            if ok:
                valid_workers.append(wid)
            else:
                self.logger.warning(
                    f"Fairness selection: excluding worker {wid} — path invalid under scenario ({feas_info})"
                )
        if not valid_workers:
            return {}, Metrics()

        # Precompute per-worker costs
        worker_costs = {}
        for wid in valid_workers:
            cr = compute_cost(
                {wid: self.worker_solutions[wid].final_path},
                {wid: self.worker_infos[wid]},
                cost_per_step,
            )
            worker_costs[wid] = cr['cost']

        selected: Dict[str, List] = {}
        budget_rem = budget

        def current_obj() -> float:
            if not selected:
                return 0.0
            mr = compute_metrics(selected, {w: self.worker_infos[w] for w in selected}, st_grid_size)
            return float(mr['objective'])

        while budget_rem > 0:
            feasible = [w for w in valid_workers if w not in selected and worker_costs[w] <= budget_rem]
            if not feasible:
                break

            # Compute Δφ and ΔF for each feasible candidate
            curr_obj_val = current_obj()
            delta_phi = {}
            delta_f = {}

            for u in feasible:
                tmp = dict(selected)
                tmp[u] = self.worker_solutions[u].final_path
                mr = compute_metrics(tmp, {w: self.worker_infos[w] for w in tmp}, st_grid_size)
                delta_phi[u] = float(mr['objective']) - curr_obj_val
                if use_fairness:
                    delta_f[u] = 1.0 / (1.0 + self.his_selection_records.get(u, 0))

            phi_vals = np.array([delta_phi[u] for u in feasible])
            phi_min, phi_max = phi_vals.min(), phi_vals.max()
            phi_norm = {}
            for i, u in enumerate(feasible):
                phi_norm[u] = (phi_vals[i] - phi_min) / (phi_max - phi_min) if phi_max > phi_min else 0.5

            if use_fairness:
                f_vals = np.array([delta_f[u] for u in feasible])
                f_min, f_max = f_vals.min(), f_vals.max()
                f_norm = {}
                for i, u in enumerate(feasible):
                    f_norm[u] = (f_vals[i] - f_min) / (f_max - f_min) if f_max > f_min else 0.5
                scores = {
                    u: self.beta * phi_norm[u] + (1 - self.beta) * f_norm[u] for u in feasible
                }
                max_score = max(scores.values())
                tied = [u for u in feasible if scores[u] >= max_score - self.epsilon]
                if len(tied) == 1:
                    u_star = tied[0]
                else:
                    u_star = await self._resolve_selection_tie(
                        tied, delta_phi=delta_phi, delta_f=delta_f
                    )
                score_log = f"J={scores[u_star]:.3f}"
            else:
                scores = phi_norm
                max_phi = max(delta_phi.values())
                tied = [u for u in feasible if delta_phi[u] >= max_phi - self.epsilon]
                u_star = tied[0] if len(tied) == 1 else max(tied, key=lambda u: delta_phi[u])
                score_log = f"Δφ={delta_phi[u_star]:.3f}"

            selected[u_star] = self.worker_solutions[u_star].final_path
            budget_rem -= worker_costs[u_star]
            self.logger.info(
                f"Selected {u_star}: {score_log}, cost={worker_costs[u_star]:.1f}, "
                f"budget_rem={budget_rem:.1f}"
            )

        # Compute final metrics
        if selected:
            mr = compute_metrics(selected, {w: self.worker_infos[w] for w in selected}, st_grid_size)
            cr = compute_cost(selected, {w: self.worker_infos[w] for w in selected}, cost_per_step)
            metrics = Metrics(
                covered_count=mr.get('covered_count', 0),
                entropy=round(mr.get('entropy', 0.0), 3),
                objective=round(float(mr.get('objective', 0.0)), 3),
                cost=round(float(cr.get('cost', 0.0)), 1),
            )
        else:
            metrics = Metrics()

        self.logger.info(f"Selected {len(selected)} workers, metrics: {metrics}")
        return selected, metrics

    def _deterministic_tiebreak(
        self,
        tied_wids: List[str],
        delta_phi: Dict[str, float],
        delta_f: Optional[Dict[str, float]] = None,
    ) -> str:
        """Break ties without LLM: highest ΔF, then highest Δφ, then lexicographic worker id."""
        def sort_key(wid: str):
            f_gain = delta_f.get(wid, 0.0) if delta_f else 0.0
            return (f_gain, delta_phi.get(wid, 0.0), wid)

        return max(tied_wids, key=sort_key)

    async def _resolve_selection_tie(
        self,
        tied_wids: List[str],
        *,
        delta_phi: Dict[str, float],
        delta_f: Optional[Dict[str, float]] = None,
    ) -> str:
        """Resolve ε-tie among candidates via LLM or deterministic rule (ablation)."""
        tied = list(tied_wids)
        if not self.enable_llm_tiebreak:
            u_star = self._deterministic_tiebreak(tied, delta_phi, delta_f)
            self.logger.info(
                f"Tie among {len(tied)} candidates, deterministic tie-break → {u_star}"
            )
            return u_star

        if len(tied) > 5:
            self.logger.info(f"Tie among {len(tied)} candidates, sampling 5 for LLM tie-break.")
            tied = random.sample(tied, 5)
        else:
            self.logger.info(f"Tie among {len(tied)} candidates, using LLM tie-break.")
        return await self._llm_tiebreak(tied)

    async def _llm_tiebreak(self, tied_wids: List[str]) -> str:
        """Use LLM to break ties based on fairness principles."""
        profiles = []
        for i, wid in enumerate(tied_wids):
            agent = self.participant_agents.get(wid)
            profile_str = agent.get_profile_str() if agent else f"Worker {wid}"
            h = self.his_selection_records.get(wid, 0)
            profiles.append(f"[{i}] {profile_str}\n  Historical selections: {h}")

        prompt = TIE_BREAK_PROMPT.format(candidate_profiles="\n\n".join(profiles))

        try:
            self.logger.debug(f"[LLM Input] tie-break prompt:\n{prompt}")
            result = await Runner.run(self.tiebreak_agent, prompt)
            record_run_result_usage(
                self.logger,
                self._llm_usage_totals,
                result,
                "coordinator.tie_break",
            )
            self.logger.debug(f"[LLM Output] tie-break result: {result.final_output}")
            idx = int(result.final_output.strip())
            if 0 <= idx < len(tied_wids):
                return tied_wids[idx]
        except Exception as e:
            self.logger.warning(f"Tie-break LLM failed: {e}, using random.")

        return random.choice(tied_wids)

    # ── Algorithm 3: Negotiation-Based Route Refinement ───────────────────

    async def _negotiation_refinement(
        self,
        solution: Dict[str, List],
        instructions: str,
    ) -> Tuple[Dict[str, List], set]:
        """
        Algorithm 3: Multi-round negotiation with feedback accumulation.
        - N pair attempts, K rounds per pair
        - Feedback (f_u, f_v) and incentives (I_u, I_v) accumulate
        - Failed pairs added to F (skipped, not removed)
        """
        self.logger.info("=== Algorithm 3: Negotiation-Based Refinement ===")

        failed_pairs = set()  # F
        done_pairs = set()    # successfully negotiated pairs
        refined = dict(solution)

        for n in range(1, self.max_pair_attempts + 1):
            # Find max-overlap pair not in failed or done set
            wid1, wid2, max_overlap = self._find_max_overlap_pair(refined, failed_pairs | done_pairs)

            if max_overlap < self.overlap_threshold:
                self.logger.info(f"Attempt {n}: max overlap {max_overlap:.4f} < τ, stopping.")
                break

            self.logger.info(f"Attempt {n}/{self.max_pair_attempts}: pair ({wid1}, {wid2}), overlap={max_overlap:.2%}")

            # Initialize feedback and incentive accumulators
            f_u, f_v = "", ""
            I_u, I_v = "", ""
            success = False

            for k in range(1, self.max_nego_rounds + 1):
                self.logger.info(f"  Round {k}/{self.max_nego_rounds}")

                # CA_Refine: coordinator proposes rerouted paths
                reroute_plan = await self._propose_reroute(
                    wid1, wid2, refined[wid1], refined[wid2],
                    f_u, f_v, max_overlap, instructions,
                )

                if reroute_plan is None:
                    self.logger.warning(f"  Round {k}: reroute proposal failed.")
                    continue

                # Validate and fix
                reroute_plan = await self._validate_and_fix_reroute(
                    wid1, wid2, refined, reroute_plan, instructions
                )

                # Ensure correct worker mapping
                if reroute_plan.first_worker_id != wid1:
                    reroute_plan.first_worker_id, reroute_plan.second_worker_id = reroute_plan.second_worker_id, reroute_plan.first_worker_id
                    reroute_plan.first_rerouted_path, reroute_plan.second_rerouted_path = reroute_plan.second_rerouted_path, reroute_plan.first_rerouted_path

                if reroute_plan.first_worker_id != wid1 or reroute_plan.second_worker_id != wid2:
                    self.logger.warning(f"  Round {k}: worker ID mismatch in reroute plan, skipping.")
                    continue

                path1 = reroute_plan.first_rerouted_path
                path2 = reroute_plan.second_rerouted_path
                I_u = reroute_plan.first_incentive
                I_v = reroute_plan.second_incentive

                # PA_Feedback: get participant responses (parallel)
                (a_u, new_f_u), (a_v, new_f_v) = await asyncio.gather(
                    self.participant_agents[wid1].evaluate_reroute(path1, I_u, f_v),
                    self.participant_agents[wid2].evaluate_reroute(path2, I_v, f_u),
                )

                # Accumulate feedback
                f_u = f"{f_u}\nRound {k}: {new_f_u}".strip()
                f_v = f"{f_v}\nRound {k}: {new_f_v}".strip()

                self.logger.info(f"  Round {k}: agreement_u={a_u}, agreement_v={a_v}")

                if a_u and a_v:
                    refined[wid1] = path1
                    refined[wid2] = path2
                    success = True
                    done_pairs.add((wid1, wid2))
                    self.logger.info(f"  Both agreed! Routes updated.")
                    break

            if not success:
                failed_pairs.add((wid1, wid2))
                self.logger.info(f"  Pair ({wid1}, {wid2}) failed after {self.max_nego_rounds} rounds, added to F.")

        self.logger.info(f"Negotiation complete. {len(failed_pairs)} failed pairs.")
        return refined, failed_pairs

    def _find_max_overlap_pair(
        self, solution: Dict[str, List], failed_pairs: set
    ) -> Tuple[str, str, float]:
        """Find the pair with maximum path overlap not in failed set."""
        max_overlap = 0.0
        best_pair = ("", "")
        wids = list(solution.keys())

        for i in range(len(wids)):
            for j in range(i + 1, len(wids)):
                w1, w2 = wids[i], wids[j]
                if (w1, w2) in failed_pairs or (w2, w1) in failed_pairs:
                    continue
                set1 = set(tuple(p) for p in solution[w1])
                set2 = set(tuple(p) for p in solution[w2])
                union = len(set1 | set2)
                overlap = len(set1 & set2) / float(union) if union > 0 else 0.0
                if overlap > max_overlap:
                    max_overlap = overlap
                    best_pair = (w1, w2)

        return best_pair[0], best_pair[1], max_overlap

    async def _run_reroute_agent(
        self, prompt: str, usage_suffix: str
    ) -> Optional[PathReroutePlan]:
        """Run reroute_agent and recover PathReroutePlan from markdown-wrapped JSON if needed."""
        label = f"coordinator.{usage_suffix}"
        try:
            self.logger.debug(f"[LLM Input] {usage_suffix} prompt:\n{prompt}")
            result = await Runner.run(self.reroute_agent, prompt)
            record_run_result_usage(
                self.logger,
                self._llm_usage_totals,
                result,
                label,
            )
            output = result.final_output
            self.logger.debug(
                f"[LLM Output] {usage_suffix} result: path1={output.first_rerouted_path}, "
                f"path2={output.second_rerouted_path}, explanation={output.explanation}"
            )
            return output
        except Exception as e:
            recovered = recover_path_reroute_plan_from_agent_error(e)
            if recovered is not None:
                self.logger.warning(
                    f"[JSON Recovery] {usage_suffix}: parsed PathReroutePlan from non-JSON model output"
                )
                self.logger.debug(
                    f"[LLM Output] {usage_suffix} recovered: path1={recovered.first_rerouted_path}, "
                    f"path2={recovered.second_rerouted_path}"
                )
                return recovered
            self.logger.error(f"{usage_suffix} error: {e}")
            return None

    async def _propose_reroute(
        self, wid1, wid2, route1, route2, f_u, f_v, overlap, instructions
    ) -> PathReroutePlan:
        """CA_Refine: propose rerouted paths using LLM.

        Injects batch memory section if available to provide context from similar past problems.
        """
        d1 = self.worker_infos[wid1]
        d2 = self.worker_infos[wid2]
        gx, gy, ts = self.task_settings['st_grid_size']

        p1 = self.participant_agents[wid1].get_profile_str() if wid1 in self.participant_agents else ""
        p2 = self.participant_agents[wid2].get_profile_str() if wid2 in self.participant_agents else ""

        # Build batch memory section
        batch_memory_section = ""
        if self.batch_memory is not None and self._batch_query_vector is not None:
            batch_memory_section = self.batch_memory.to_prompt_section(
                self._batch_query_vector,
                context="coordinator",
            )

        prompt = REROUTE_PROMPT.format(
            wid1=wid1, wid2=wid2,
            route1=route1, route2=route2,
            profile1=p1, profile2=p2,
            feedback1=f_u or "None", feedback2=f_v or "None",
            overlap=overlap,
            grid_x=gx, grid_y=gy, time_steps=ts,
            origin1=d1[0], dest1=d1[1], tdep1=d1[2], tarr1=d1[3], speed1=d1[4],
            origin2=d2[0], dest2=d2[1], tdep2=d2[2], tarr2=d2[3], speed2=d2[4],
            instructions=instructions,
            batch_memory_section=batch_memory_section,
        )

        output = await self._run_reroute_agent(prompt, "reroute_propose")
        if output is None:
            self.logger.error("Reroute proposal error: no valid PathReroutePlan from model")
        return output

    async def _validate_and_fix_reroute(
        self, wid1, wid2, original, plan: PathReroutePlan, instructions
    ) -> PathReroutePlan:
        """Validate rerouted paths and attempt fixes if infeasible."""
        blocked_area = self._scenario_constraints.get('blocked_area', [])
        speed_ratio = self._scenario_constraints.get('speed_reduction_ratio', 1.0)
        visited_per_worker = self._scenario_constraints.get('visited_area_per_worker', {})

        # Use the *current* plan's worker_id mapping to fetch the right per-worker visited cells.
        for attempt in range(3):
            v1 = list(visited_per_worker.get(str(plan.first_worker_id), []))
            v2 = list(visited_per_worker.get(str(plan.second_worker_id), []))
            c1 = check_path_feasibility(
                plan.first_rerouted_path,
                self.worker_infos.get(plan.first_worker_id, self.worker_infos[wid1]),
                st_grid_size=self.task_settings['st_grid_size'],
                blocked_area=blocked_area,
                visited_area=v1,
                speed_reduction_ratio=speed_ratio,
            )
            c2 = check_path_feasibility(
                plan.second_rerouted_path,
                self.worker_infos.get(plan.second_worker_id, self.worker_infos[wid2]),
                st_grid_size=self.task_settings['st_grid_size'],
                blocked_area=blocked_area,
                visited_area=v2,
                speed_reduction_ratio=speed_ratio,
            )

            if c1['feasible'] and c2['feasible']:
                return plan

            self.logger.info(f"Reroute fix attempt {attempt + 1}")

            d1, d2 = self.worker_infos[wid1], self.worker_infos[wid2]
            gx, gy, ts = self.task_settings['st_grid_size']

            retry_prompt = REROUTE_RETRY_PROMPT.format(
                wid1=wid1, wid2=wid2,
                check1=c1['info'] if not c1['feasible'] else "Feasible",
                check2=c2['info'] if not c2['feasible'] else "Feasible",
                orig_path1=original.get(wid1, []),
                orig_path2=original.get(wid2, []),
                origin1=d1[0], dest1=d1[1], tdep1=d1[2], tarr1=d1[3], speed1=d1[4],
                origin2=d2[0], dest2=d2[1], tdep2=d2[2], tarr2=d2[3], speed2=d2[4],
                grid_x=gx, grid_y=gy, time_steps=ts,
                instructions=instructions,
            )

            fixed = await self._run_reroute_agent(retry_prompt, "reroute_retry")
            if fixed is None:
                self.logger.error("Reroute retry error: no valid PathReroutePlan from model")
                break
            plan = fixed

        return plan
