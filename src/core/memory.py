"""
Memory system for agent learning and coordination.

Three memory types:
1. IterationMemory — within-problem refinement history (prompt-based)
2. CoverageMemory — cross-worker path coordination (prompt-based)
3. BatchMemory — cross-problem experience storage (JSON + numpy cosine similarity)
"""

import json
import os
from dataclasses import dataclass, asdict
from typing import Dict, List, Set, Tuple, Optional
import numpy as np
from datetime import datetime
import uuid


# ============================================================================
# IterationMemory — Refinement iteration history (within-problem)
# ============================================================================

@dataclass
class IterationRecord:
    """One refinement iteration's result."""
    iteration: int
    path_summary: str        # first 10 waypoints as text
    utility: float           # U = λ*align + (1-λ)*coverage
    alignment_score: float
    coverage_score: float
    explanation: str
    was_best: bool
    infeasible: bool = False


class IterationMemory:
    """Track refinement iterations within generate_path_plan().

    Discarded after each problem; used to inject iteration history into
    the next refinement iteration's prompt.
    """

    def __init__(self):
        self._records: List[IterationRecord] = []

    def record(
        self,
        iteration: int,
        path: List,
        utility: float,
        alignment_score: float,
        coverage_score: float,
        explanation: str,
        was_best: bool,
        infeasible: bool = False,
    ) -> None:
        """Record the result of one refinement iteration."""
        # Summarize path: first 10 waypoints
        path_summary = str(path[:10]) if path else "empty"

        record = IterationRecord(
            iteration=iteration,
            path_summary=path_summary,
            utility=utility,
            alignment_score=alignment_score,
            coverage_score=coverage_score,
            explanation=explanation,
            was_best=was_best,
            infeasible=infeasible,
        )
        self._records.append(record)

    def to_prompt_section(self) -> str:
        """Render past iterations as text block for injection into next iteration's prompt.

        Returns empty string if no iterations recorded (iteration 1) or no memory.
        """
        if not self._records:
            return ""

        lines = ["Previous refinement attempts (do not repeat these strategies):"]

        for rec in self._records:
            if rec.infeasible:
                status = "INFEASIBLE"
            elif rec.was_best:
                status = "[NEW BEST]"
            else:
                status = "accepted" if rec.iteration > 1 else "baseline"

            lines.append(
                f"  Iteration {rec.iteration}: utility={rec.utility:.3f} "
                f"(align={rec.alignment_score:.3f}, cov={rec.coverage_score:.3f}) [{status}]"
            )
            lines.append(f"    Path summary: {rec.path_summary}")
            lines.append(f"    LLM reasoning: {rec.explanation[:100]}...")

        # Add insight if we have regression
        if len(self._records) >= 2:
            best_idx = max(range(len(self._records)),
                          key=lambda i: self._records[i].utility)
            if best_idx < len(self._records) - 1:
                best_u = self._records[best_idx].utility
                current_u = self._records[-1].utility
                if current_u < best_u - 0.01:
                    lines.append(
                        f"\n  [WARNING] Regression detected: best was iteration {best_idx + 1} "
                        f"(utility={best_u:.3f}). Try a substantially different approach."
                    )

        return "\n".join(lines)


# ============================================================================
# CoverageMemory — Cross-worker coverage coordination (within-problem)
# ============================================================================

class CoverageMemory:
    """Track cell coverage across workers during sequential path generation.

    Used when workers are generated sequentially; each worker knows what
    cells have been covered by prior workers.
    """

    def __init__(self, st_grid_size: Tuple[int, int, int]):
        self._covered_cells: Set[Tuple[int, int, int]] = set()
        self._coverage_by_worker: Dict[str, int] = {}
        self._st_grid_size = st_grid_size
        self._total_cells = st_grid_size[0] * st_grid_size[1] * st_grid_size[2]

    def register_path(self, worker_id: str, path: List[List[int]]) -> None:
        """Add a completed worker's path to the shared coverage set."""
        new_cells = 0
        for waypoint in path:
            if len(waypoint) >= 3:
                x, y, t = waypoint[0], waypoint[1], waypoint[2]
                cell = (x, y, t)
                if cell not in self._covered_cells:
                    self._covered_cells.add(cell)
                    new_cells += 1

        self._coverage_by_worker[worker_id] = new_cells

    def to_prompt_section(self, worker_id: str) -> str:
        """Render coverage state for injection into next worker's path prompt.

        Returns empty string if no coverage yet (first worker).
        """
        if not self._covered_cells:
            return ""

        grid_x, grid_y, grid_t = self._st_grid_size
        coverage_frac = len(self._covered_cells) / self._total_cells

        lines = [
            f"Collaborative coverage state (earlier workers have covered these areas):",
            f"  Already covered: {len(self._covered_cells)} / {self._total_cells} cells ({coverage_frac:.1%})",
        ]

        # Identify dense/sparse quadrants
        # Split grid into 2x2 spatial quadrants (ignore time for simplicity)
        quadrants = {
            "NW": (0, grid_x // 2, 0, grid_y // 2),
            "NE": (grid_x // 2, grid_x, 0, grid_y // 2),
            "SW": (0, grid_x // 2, grid_y // 2, grid_y),
            "SE": (grid_x // 2, grid_x, grid_y // 2, grid_y),
        }

        density = {}
        for quad_name, (x_min, x_max, y_min, y_max) in quadrants.items():
            quad_cells = sum(
                1 for (x, y, t) in self._covered_cells
                if x_min <= x < x_max and y_min <= y < y_max
            )
            quad_total = (x_max - x_min) * (y_max - y_min) * grid_t
            density[quad_name] = quad_cells / quad_total if quad_total > 0 else 0.0

        dense_quads = sorted(density.keys(), key=lambda q: density[q], reverse=True)[:2]
        sparse_quads = sorted(density.keys(), key=lambda q: density[q])[:2]

        lines.append(f"  Dense zones (avoid repetition): {', '.join(dense_quads)}")
        lines.append(f"  Sparse zones (high value): {', '.join(sparse_quads)}")

        # Worker contribution history
        contrib_lines = []
        for wid, count in sorted(self._coverage_by_worker.items()):
            contrib_lines.append(f"{wid}: {count} cells")
        if contrib_lines:
            lines.append(f"  Prior contributions: {', '.join(contrib_lines)}")

        lines.append(
            "  Strategy: Route through underexplored regions to maximize complementary coverage."
        )

        return "\n".join(lines)

    def covered_count(self) -> int:
        return len(self._covered_cells)

    def coverage_fraction(self) -> float:
        return len(self._covered_cells) / self._total_cells if self._total_cells > 0 else 0.0


# ============================================================================
# BatchMemory — Cross-problem experience storage (JSON + cosine similarity)
# ============================================================================

class BatchMemory:
    """Store and retrieve cross-problem experience.

    Uses JSON file at {logger_path}/batch_memory.json.
    Feature vectors are 9-dim, compared via cosine similarity.
    No external vector DB required.
    """

    MAX_ENTRIES = 200
    TOP_K_RETRIEVE = 3

    def __init__(self, memory_file: str):
        self.memory_file = memory_file
        self._entries: List[Dict] = []
        self._load()

    def _load(self) -> None:
        """Load batch memory from JSON file."""
        if os.path.exists(self.memory_file):
            try:
                with open(self.memory_file, 'r') as f:
                    data = json.load(f)
                    if isinstance(data, dict) and 'entries' in data:
                        self._entries = data['entries']
            except Exception:
                # Silently start empty on corrupt file
                self._entries = []

    def save(self) -> None:
        """Persist batch memory to JSON atomically."""
        os.makedirs(os.path.dirname(self.memory_file), exist_ok=True)

        data = {
            'version': 1,
            'entries': self._entries,
        }

        # Atomic write
        tmp_path = self.memory_file + '.tmp'
        with open(tmp_path, 'w') as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, self.memory_file)

    @staticmethod
    def build_feature_vector(
        problem_fingerprint: Dict,
        worker_profiles: Dict,
        instruction_type: str,
    ) -> np.ndarray:
        """Build 9-dim feature vector for a problem.

        Dimensions:
        0-4: worker type fractions (eco, city, industrial, community, explorer)
        5: instruction type (0/0.33/0.67/1.0)
        6: grid size normalized (current / 32*32*32)
        7: worker count normalized (current / 100)
        8: budget fraction (total_budget / (worker_count * 10))
        """
        # Worker type distribution
        type_dist = problem_fingerprint.get('worker_type_distribution', {})
        eco_frac = type_dist.get('eco_enthusiast', 0.0)
        city_frac = type_dist.get('city_dweller', 0.0)
        ind_frac = type_dist.get('industrial_worker', 0.0)
        comm_frac = type_dist.get('community_helper', 0.0)
        expl_frac = type_dist.get('explorer', 0.0)

        # Instruction type to scalar
        instr_to_val = {
            'default': 0.0,
            'more_specific_data': 0.38,
            'area_blocked': 0.22,
            'priority_area': 0.38,
            'mid_path_visiting': 0.48,
            'bad_weather': 1.0,
        }
        instr_val = instr_to_val.get(instruction_type, 0.0)

        # Grid size normalized
        grid = problem_fingerprint.get('grid', [8, 8, 8])
        grid_prod = grid[0] * grid[1] * grid[2]
        grid_norm = min(1.0, grid_prod / (32 * 32 * 32))

        # Worker count normalized
        worker_count = problem_fingerprint.get('worker_count', 20)
        worker_norm = min(1.0, worker_count / 100)

        # Budget fraction (will be computed in main.py and passed)
        # For now, use a placeholder
        budget_ratio = 0.5

        vec = np.array([
            eco_frac,
            city_frac,
            ind_frac,
            comm_frac,
            expl_frac,
            instr_val,
            grid_norm,
            worker_norm,
            budget_ratio,
        ], dtype=np.float32)

        return vec

    @staticmethod
    def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom < 1e-10:
            return 0.0
        return float(np.dot(a, b) / denom)

    def retrieve_similar(
        self,
        query_vector: np.ndarray,
        top_k: int = None,
        min_similarity: float = 0.85,
    ) -> List[Dict]:
        """Retrieve top-k similar past problems via cosine similarity.

        Args:
            query_vector: 9-dim feature vector for current problem
            top_k: how many to retrieve (default: self.TOP_K_RETRIEVE)
            min_similarity: minimum cosine sim threshold (default: 0.85)

        Returns:
            List of entry dicts, sorted by similarity descending.
        """
        if top_k is None:
            top_k = self.TOP_K_RETRIEVE

        if not self._entries:
            return []

        similarities = []
        for entry in self._entries:
            vec = np.array(entry.get('feature_vector', []), dtype=np.float32)
            sim = self._cosine_sim(query_vector, vec)
            if sim >= min_similarity:
                similarities.append((sim, entry))

        similarities.sort(key=lambda x: x[0], reverse=True)
        return [entry for _, entry in similarities[:top_k]]

    def to_prompt_section(
        self,
        query_vector: np.ndarray,
        context: str = "coordinator",
        worker_type: str = None,
    ) -> str:
        """Format similar past problems as a prompt section.

        Args:
            query_vector: 9-dim feature vector
            context: "coordinator" or "participant"
            worker_type: if "participant", only include tips for this type

        Returns:
            Text section for prompt injection, or empty string.
        """
        similar = self.retrieve_similar(query_vector)
        if not similar:
            return ""

        lines = ["Reference from similar past problems:"]

        for i, entry in enumerate(similar[:2]):  # Show top 2 matches
            fingerprint = entry.get('problem_fingerprint', {})
            outcome = entry.get('outcome', {})
            strategy = entry.get('strategy_notes', {})
            tips = entry.get('tips', [])

            sim_score = self._cosine_sim(
                query_vector,
                np.array(entry.get('feature_vector', []), dtype=np.float32)
            )

            dataset = fingerprint.get('dataset', '?')
            size = fingerprint.get('size', '?')
            timestamp = entry.get('timestamp', '')[:10]  # YYYY-MM-DD

            lines.append(f"\n  [{i+1}] Similarity {sim_score:.2f} | {dataset}/{size} ({timestamp}):")
            lines.append(
                f"      Outcome: objective={outcome.get('objective', 0):.3f}, "
                f"alignment={outcome.get('alignment', 0):.3f}, "
                f"coverage={outcome.get('coverage_fraction', 0):.1%}"
            )

            # Filter tips for context
            if context == "participant" and worker_type:
                relevant_tips = [t for t in tips if worker_type.lower() in t.lower()]
                if not relevant_tips:
                    relevant_tips = tips[:1]
            else:
                relevant_tips = tips[:2]

            for tip in relevant_tips:
                lines.append(f"      - {tip}")

        return "\n".join(lines)

    def store(
        self,
        problem_fingerprint: Dict,
        feature_vector: np.ndarray,
        outcome: Dict,
        strategy_notes: Dict,
        tips: List[str],
    ) -> None:
        """Store a new problem experience.

        Args:
            problem_fingerprint: dict with dataset, size, grid, instruction_type, worker_count, worker_type_distribution
            feature_vector: 9-dim numpy array
            outcome: dict with objective, alignment, coverage_fraction, cost, failed_pair_count
            strategy_notes: dict with effective_worker_types, failed_negotiation_pairs, rerouting_acceptance_rate, etc.
            tips: list of string insights
        """
        entry = {
            'id': str(uuid.uuid4()),
            'timestamp': datetime.utcnow().isoformat(),
            'problem_fingerprint': problem_fingerprint,
            'feature_vector': feature_vector.tolist(),
            'outcome': outcome,
            'strategy_notes': strategy_notes,
            'tips': tips[:5],  # cap at 5 tips
        }

        self._entries.append(entry)

        # Rotate out oldest entries if over max
        if len(self._entries) > self.MAX_ENTRIES:
            self._entries = self._entries[-self.MAX_ENTRIES:]
