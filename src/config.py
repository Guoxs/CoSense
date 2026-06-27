import ast
import os
import pathlib
import re
from dataclasses import dataclass, field
import json
from typing import Any, Iterable, List, Optional

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

ROOT_PATH = pathlib.Path(__file__).parent.parent.resolve()

# Load .env file if available
if load_dotenv:
    env_paths = [
        ROOT_PATH / ".env",  # Project root
        pathlib.Path(".env"),  # Current directory
    ]
    for env_path in env_paths:
        if env_path.exists():
            load_dotenv(str(env_path), verbose=False)
            break


@dataclass
class LLMConfig:
    model_name: str = "gpt-4.1-mini-2025-04-14"
    base_url: str = ""
    api_key: str = ""
    temperature: float = 0.8
    max_tokens: int = 4096

    def __post_init__(self):
        """Load values from environment variables if not explicitly set."""
        if not self.model_name:
            self.model_name = os.environ.get("MAPUS_MODEL", "gpt-4.1-mini-2025-04-14")
        if not self.base_url:
            self.base_url = os.environ.get("MAPUS_BASE_URL", "")
        if not self.api_key:
            self.api_key = os.environ.get("MAPUS_API_KEY", "")

    def apply_env(self):
        """Override fields from environment variables if set."""
        env_model = os.environ.get("MAPUS_MODEL")
        if env_model:
            self.model_name = env_model

        env_base_url = os.environ.get("MAPUS_BASE_URL")
        if env_base_url:
            self.base_url = env_base_url

        env_api_key = os.environ.get("MAPUS_API_KEY")
        if env_api_key:
            self.api_key = env_api_key

        # Validate that API key is set
        if not self.api_key:
            raise ValueError(
                "MAPUS_API_KEY not set. Please set it via:\n"
                "  1. .env file: MAPUS_API_KEY=your-key\n"
                "  2. Environment: export MAPUS_API_KEY=your-key\n"
                "  3. CLI argument: --api-key your-key"
            )

        # Validate that base URL is set
        if not self.base_url:
            raise ValueError(
                "MAPUS_BASE_URL not set. Please set it via:\n"
                "  1. .env file: MAPUS_BASE_URL=https://...\n"
                "  2. Environment: export MAPUS_BASE_URL=https://...\n"
                "  3. Default: https://vip.yi-zhan.top/v1"
            )


@dataclass
class Config:
    # Paths
    output_path: str = str(ROOT_PATH / "outputs")
    # Optional override: append after model in logger_path (replaces instruction_type segment).
    run_subdir: str = ""
    # Optional override for problem_sets JSONL path (see ProblemSampler).
    problem_sets_file: str = ""

    # Experiment
    random_seed: int = 2026

    # Dataset
    dataset_name: str = "divvy_chicago"  # "T-Drive", "Grab-Posisi", "citibike_nyc", "divvy_chicago", "london_bikes"
    problem_size: str = "small"    # "small", "medium", "large"
    mode: str = "validation"        # "test" or "validation"
    problem_num: int = 10
    resume_num: int = 0
    test_problem_id: int = 1
    regenerate_problems: bool = False

    # Algorithm
    baseline: str = "MSA"         # shortest, RN, TVPG, TCPG, MSA, MSAGI, GraphDP
    selection_method: str = "fairness"  # UR, LS, CG, fairness, llm
    instruction_type: str = "default"
    # If set, substitutes `{value}` in INSTRUCTIONS[instruction_type]['template']; otherwise uses entry's placeholder_value.
    instruction_value: Optional[Any] = None

    # History persistence
    history_file: str = ""          # path to selection_history.json; empty = auto-derive

    # Memory system
    enable_memory: bool = True       # enable cross-problem batch memory learning
    memory_file: str = ""           # path to batch_memory.json; empty = auto-derive

    # Algorithm parameters
    selection_beta: float = 0.5     # trade-off between coverage and fairness
    selection_epsilon: float = 1e-3 # tie threshold
    max_negotiation_rounds: int = 5 # K: rounds per pair
    max_pair_attempts: int = 10     # N: total pair attempts
    overlap_threshold: float = 1e-3 # τ: minimum overlap to trigger negotiation
    max_refine_iterations: int = 5  # I_max: route refinement iterations
    utility_lambda: float = 0.5    # λ: trade-off in utility
    # If True, all participants run generate_path_plan concurrently without CoverageMemory sharing
    # (negotiation may still reduce overlap later). Default False preserves sequential complementary coverage.
    parallel_path_collection: bool = True

    # ── Ablation study toggles (all True = full MAPUS pipeline) ─────────────
    ablation_name: str = ""
    # 1) Preference-aware route generation (Algorithm 1, participant LLM refinement).
    #    False → use routes from baseline only (set baseline="MSA" for MSA paths; no participant LLM).
    enable_preference_aware_routes: bool = True
    # 2) Fairness-aware participant selection (Algorithm 2, Δφ + ΔF with β).
    #    False → coverage-only greedy under budget (no ΔF term).
    #    Can also tune fairness weight via selection_beta (1.0 = coverage only, 0.0 = fairness only).
    enable_fairness_selection: bool = True
    # 2b) LLM tie-break when multiple candidates tie within ε in Algorithm 2.
    #     False → deterministic tie-break (highest ΔF, then highest Δφ, then worker id).
    enable_llm_tiebreak: bool = True
    # 3) Negotiation-based route refinement (Algorithm 3).
    #    False → skip overlap negotiation after selection.
    enable_negotiation: bool = True

    # LLM
    llm: LLMConfig = field(default_factory=LLMConfig)

    def __post_init__(self):
        self.llm.apply_env()
        # Validate required settings
        if not self.llm.api_key:
            raise ValueError(
                "MAPUS_API_KEY is not configured. Please set it in .env or via environment variable."
            )

    @property
    def dataset_config(self):
        return DATASETS[self.dataset_name]

    @property
    def scale_config(self):
        return self.dataset_config["problem_scales"][self.problem_size]

    @property
    def st_grid_size(self):
        return self.scale_config["st_grid_size"]

    @property
    def total_budget(self):
        return self.scale_config["total_budget"]

    @property
    def worker_num(self):
        return self.scale_config["worker_num"]

    @property
    def reward_per_step(self):
        return self.scale_config["reward_per_step"]

    @property
    def dataset_path(self):
        return self.dataset_config["dataset_path"]

    @property
    def data_root_path(self):
        return self.dataset_config["data_root_path"]

    @property
    def landuse_file_path(self):
        return self.dataset_config["landuse_file_path"]

    @property
    def crime_file_path(self):
        return self.dataset_config["crime_file_path"]

    @property
    def economic_file_path(self):
        return self.dataset_config["economic_file_path"]

    @property
    def logger_path(self):
        parts = [
            self.output_path,
            "llm_agents",
            self.dataset_name,
            self.problem_size,
            self.llm.model_name,
        ]
        if self.ablation_name:
            parts.extend([self.ablation_name])
        if self.run_subdir:
            parts.append(self.run_subdir)
        elif self.instruction_type == "specific_data_collection":
            parts.extend([
                self.instruction_type,
                specific_data_collection_path_segment(self.instruction_value),
            ])
        else:
            parts.append(self.instruction_type)
        return os.path.join(*parts)

    @property
    def instruction(self) -> str:
        """Formatted coordinator instruction text for prompts (global / negotiation context)."""
        return format_instruction_text(self.instruction_type, self.instruction_value)


# ---------------------------------------------------------------------------
# Dataset definitions
# ---------------------------------------------------------------------------

DATASETS = {
    "T-Drive": {
        "dataset_path": str(ROOT_PATH / "datasets" / "T-Drive" / "processed_data.csv"),
        "data_root_path": str(ROOT_PATH / "datasets" / "T-Drive"),
        "landuse_file_path": str(ROOT_PATH / "datasets" / "T-Drive" / "landuse_index" / "landuse_distribution.csv"),
        "crime_file_path": str(ROOT_PATH / "datasets" / "T-Drive" / "crime_index" / "crime_risk_map.csv"),
        "economic_file_path": str(ROOT_PATH / "datasets" / "T-Drive" / "economic_index" / "economic_index.csv"),
        "roi_range": [39.83281, 39.97849, 116.27372, 116.48087],
        "date": ["2008-02-02", "2008-02-03", "2008-02-04", "2008-02-05",
                  "2008-02-06", "2008-02-07", "2008-02-08"],
        "time_interval": 15,
        "problem_scales": {
            "small":  {"st_grid_size": [8, 8, 8],    "time_period": 120, "worker_num": 20, "total_budget": 40.0, "reward_per_step": 1.0, "travel_speed": 1.0},
            "medium": {"st_grid_size": [16, 16, 16], "time_period": 240, "worker_num": 40, "total_budget": 60.0, "reward_per_step": 0.5, "travel_speed": 2.0},
            "large":  {"st_grid_size": [32, 32, 32], "time_period": 480, "worker_num": 60, "total_budget": 100.0, "reward_per_step": 0.25, "travel_speed": 4.0},
            "huge":  {"st_grid_size": [32, 32, 32], "time_period": 480, "worker_num": 150, "total_budget": 100.0, "reward_per_step": 0.25, "travel_speed": 4.0},
            "medium_sequence": {"st_grid_size": [16, 16, 16], "time_period": 240, "worker_num": 30, "total_budget": 60.0, "reward_per_step": 0.5, "travel_speed": 2.0},
        },
    },
    "Grab-Posisi": {
        "dataset_path": str(ROOT_PATH / "datasets" / "Grab-Posisi" / "processed_data.csv"),
        "data_root_path": str(ROOT_PATH / "datasets" / "Grab-Posisi"),
        "landuse_file_path": str(ROOT_PATH / "datasets" / "Grab-Posisi" / "landuse_index" / "landuse_distribution.csv"),
        "crime_file_path": str(ROOT_PATH / "datasets" / "Grab-Posisi" / "crime_index" / "crime_risk_map.csv"),
        "economic_file_path": str(ROOT_PATH / "datasets" / "Grab-Posisi" / "economic_index" / "economic_index.csv"),
        "roi_range": [-6.3701233, -6.093893, 106.6356267, 107.1241535],
        "date": ["2019-04-18", "2019-04-19", "2019-04-20", "2019-04-21"],
        "time_interval": 15,
        "problem_scales": {
            "small":  {"st_grid_size": [8, 4, 8],   "time_period": 120,  "worker_num": 15, "total_budget": 40.0, "reward_per_step": 1.0, "travel_speed": 1.0},
            "medium": {"st_grid_size": [16, 8, 16], "time_period": 240,  "worker_num": 30, "total_budget": 60.0, "reward_per_step": 0.5, "travel_speed": 2.0},
            "large":  {"st_grid_size": [32, 16, 32],"time_period": 480, "worker_num": 30, "total_budget": 100.0, "reward_per_step": 0.25, "travel_speed": 4.0},
            "huge":  {"st_grid_size": [32, 16, 32], "time_period": 480, "worker_num": 150, "total_budget": 100.0, "reward_per_step": 0.25, "travel_speed": 4.0},
            "medium_sequence": {"st_grid_size": [16, 8, 16], "time_period": 240,  "worker_num": 30, "total_budget": 60.0, "reward_per_step": 0.25, "travel_speed": 4.0},
        },
    },
    "citibike_nyc": {
        "dataset_path": str(ROOT_PATH / "datasets" / "citibike_nyc" / "processed_data.csv"),
        "data_root_path": str(ROOT_PATH / "datasets" / "citibike_nyc"),
        "landuse_file_path": str(ROOT_PATH / "datasets" / "citibike_nyc" / "landuse_index" / "landuse_distribution.csv"),
        "crime_file_path": str(ROOT_PATH / "datasets" / "citibike_nyc" / "crime_index" / "crime_risk_map.csv"),
        "economic_file_path": str(ROOT_PATH / "datasets" / "citibike_nyc" / "economic_index" / "economic_index.csv"),
        "roi_range": [40.6334, 40.8863, -74.0867, -73.8467],
        "date": ["2024-05-20", "2024-05-21", "2024-05-22", "2024-05-23", "2024-05-24", "2024-05-25", "2024-05-26"],
        "time_interval": 15,
        "problem_scales": {
            "small":  {"st_grid_size": [4, 8, 8],    "time_period": 120, "worker_num": 20, "total_budget": 40.0, "reward_per_step": 1.0, "travel_speed": 1.0},
            "medium": {"st_grid_size": [8, 16, 16], "time_period": 240, "worker_num": 40, "total_budget": 60.0, "reward_per_step": 0.5, "travel_speed": 2.0},
            "large":  {"st_grid_size": [16, 32, 32], "time_period": 480, "worker_num": 60, "total_budget": 100.0, "reward_per_step": 0.25, "travel_speed": 4.0},
            "huge":   {"st_grid_size": [16, 32, 32], "time_period": 480, "worker_num": 150, "total_budget": 100.0, "reward_per_step": 0.25, "travel_speed": 4.0},
            "medium_sequence": {"st_grid_size": [8, 16, 16], "time_period": 240, "worker_num": 30, "total_budget": 60.0, "reward_per_step": 1.0, "travel_speed": 1.0},
        },
    },
    "divvy_chicago": {
        "dataset_path": str(ROOT_PATH / "datasets" / "divvy_chicago" / "processed_data.csv"),
        "data_root_path": str(ROOT_PATH / "datasets" / "divvy_chicago"),
        "landuse_file_path": str(ROOT_PATH / "datasets" / "divvy_chicago" / "landuse_index" / "landuse_distribution.csv"),
        "crime_file_path": str(ROOT_PATH / "datasets" / "divvy_chicago" / "crime_index" / "crime_risk_map.csv"),
        "economic_file_path": str(ROOT_PATH / "datasets" / "divvy_chicago" / "economic_index" / "economic_index.csv"),
        "roi_range": [41.6300, 42.1200, -87.8900, -87.4600],
        "date": ["2024-06-30", "2024-07-01", "2024-07-02", "2024-07-03", "2024-07-04", "2024-07-05", "2024-07-06"],
        "time_interval": 15,
        "problem_scales": {
            "small":  {"st_grid_size": [4, 8, 8],    "time_period": 120, "worker_num": 20, "total_budget": 40.0, "reward_per_step": 1.0, "travel_speed": 1.0},
            "medium": {"st_grid_size": [8, 16, 16], "time_period": 240, "worker_num": 40, "total_budget": 60.0, "reward_per_step": 0.5, "travel_speed": 2.0},
            "large":  {"st_grid_size": [16, 32, 32], "time_period": 480, "worker_num": 60, "total_budget": 100.0, "reward_per_step": 0.25, "travel_speed": 4.0},
            "huge":   {"st_grid_size": [16, 32, 32], "time_period": 480, "worker_num": 150, "total_budget": 100.0, "reward_per_step": 0.25, "travel_speed": 4.0},
            "medium_sequence": {"st_grid_size": [8, 16, 16], "time_period": 240, "worker_num": 30, "total_budget": 60.0, "reward_per_step": 1.0, "travel_speed": 1.0},
        },
    },
    "london_bikes": {
        "dataset_path": str(ROOT_PATH / "datasets" / "london_bikes" / "processed_data.csv"),
        "data_root_path": str(ROOT_PATH / "datasets" / "london_bikes"),
        "landuse_file_path": str(ROOT_PATH / "datasets" / "london_bikes" / "landuse_index" / "landuse_distribution.csv"),
        "crime_file_path": str(ROOT_PATH / "datasets" / "london_bikes" / "crime_index" / "crime_risk_map.csv"),
        "economic_file_path": str(ROOT_PATH / "datasets" / "london_bikes" / "economic_index" / "economic_index.csv"),
        "roi_range": [51.4548, 51.5494, -0.2368, -0.0023],
        "date": ["2020-05-25", "2020-05-26", "2020-05-27", "2020-05-28", "2020-05-29", "2020-05-30", "2020-05-31"],
        "time_interval": 10,
        "problem_scales": {
            "small":  {"st_grid_size": [8, 8, 8],    "time_period": 120, "worker_num": 20, "total_budget": 40.0, "reward_per_step": 1.0, "travel_speed": 1.0},
            "medium": {"st_grid_size": [16, 16, 16], "time_period": 240, "worker_num": 40, "total_budget": 60.0, "reward_per_step": 0.5, "travel_speed": 2.0},
            "large":  {"st_grid_size": [32, 32, 32], "time_period": 480, "worker_num": 60, "total_budget": 100.0, "reward_per_step": 0.25, "travel_speed": 4.0},
            "huge":   {"st_grid_size": [32, 32, 32], "time_period": 480, "worker_num": 150, "total_budget": 100.0, "reward_per_step": 0.25, "travel_speed": 4.0},
            "medium_sequence": {"st_grid_size": [16, 16, 16], "time_period": 240, "worker_num": 30, "total_budget": 60.0, "reward_per_step": 1.0, "travel_speed": 1.0},
        },
    },
}

# T-Drive medium worker_num sweep: fixed medium grid/time/budget, vary worker_num only.
WORKER_NUM_SWEEP = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
_medium_base = DATASETS["T-Drive"]["problem_scales"]["medium"]
for _w in WORKER_NUM_SWEEP:
    DATASETS["T-Drive"]["problem_scales"][f"medium_w{_w}"] = {
        **_medium_base,
        "worker_num": _w,
        "total_budget": 60.0,
    }

INSTRUCTIONS = {
        "default": {
            "description": "Default instructions",
            "template": "Please try to make your path spatially diverse.",
        },

        "specific_data_collection": {
            "description": (
                "Collect more data in specific areas. "
                "high-crime: normalized crime_rate > threshold (tool get_high_crime_area_grids); "
                "low-economic: economic_score < threshold (tool get_low_economic_area_grids); "
                "land-use (vegetation_area, …, other_area): tool get_high_landuse_area_grids(landuse_type) "
                "— cells where that type has the highest land-use share. "
            ),
            "template": "Please try to collect more data in {value} areas.",
            "placeholder_value": [{"type": "high-crime", "value": 0.35}],
        },

        "area_blocked": {
            "description": "Area blocked",
            "template": (
                "Area at coordinates {value} is temporarily blocked. "
                "You must not enter any blocked cell at any time (including while traveling). "
                "Keep your fixed origin and destination; plan detours only through non-blocked cells. "
                "If your origin or destination lies inside a blocked cell, no feasible route exists."
            ),
            'placeholder_value': [(4, 3)],
        },

        "priority_area": {
            "description": "New high-priority area",
            "template": "New high-priority sensing area at {value}. Prioritize coverage.",
            'placeholder_value': [(2, 3), (8, 3)],
        },

        "mid_path_visiting": {
            "description": "Add mid-path sensing area",
            "template": "Some workers need to pass through specific areas for their personal affairs. Here is the dictonary of worker_id and mid-path visiting area coordinates: {value}. Adjust their paths accordingly.",
            'placeholder_value': [{'worker_id': '13077', 'visit_area': [(11, 2), (13, 2)]}],
        },
    }


def _stringify_instruction_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (list, dict, tuple)):
        return json.dumps(val, ensure_ascii=False)
    return str(val)


def sanitize_path_segment(val: Any) -> str:
    """Filesystem-safe single path segment for instruction values (e.g. high-crime)."""
    s = _stringify_instruction_value(val).strip()
    if not s:
        return "default"
    s = re.sub(r"[^\w\-.]+", "_", s)
    return s[:120] or "default"


def _parse_json_or_python_literal(value: Any) -> Any:
    """Parse CLI/shell strings that may be JSON or Python literal (single-quoted dicts)."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return value
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(text)
        except (SyntaxError, ValueError):
            return value


def _iter_specific_data_collection_entries(value: Any) -> Iterable[dict]:
    """
    Yield dict entries from specific_data_collection values.

    Accepts:
      - ``[{"type": "high-crime", "value": 0.35}]`` (template wrapper list)
      - bare dict
      - CLI JSON/Python literal strings
    """
    if value is None:
        return
    if isinstance(value, str):
        parsed = _parse_json_or_python_literal(value)
        if parsed is not value:
            yield from _iter_specific_data_collection_entries(parsed)
        else:
            yield {"type": str(value).strip()}
        return
    if isinstance(value, dict):
        yield value
        return
    if isinstance(value, list):
        for item in value:
            yield from _iter_specific_data_collection_entries(item)
        return


def normalize_specific_data_collection_value(value: Any) -> Any:
    """
    Coerce one specific_data_collection template value into ``[{type, value?}, ...]``.

    Per-problem schedules should be normalized slot-by-slot via
    ``normalize_specific_data_collection_schedule``.
    """
    if value is None:
        return None
    entries = list(_iter_specific_data_collection_entries(value))
    if entries:
        return entries
    return value


def normalize_specific_data_collection_schedule(value: Any) -> Any:
    """Normalize a per-problem instruction schedule or a single template value."""
    if value is None:
        return None
    if isinstance(value, list) and len(value) > 1:
        return [normalize_specific_data_collection_value(slot) for slot in value]
    return normalize_specific_data_collection_value(value)


def get_specific_data_collection_entry(value: Optional[Any] = None) -> dict:
    """First ``{type, value?}`` entry (single-slot template / one problem)."""
    if value is None:
        value = INSTRUCTIONS["specific_data_collection"].get("placeholder_value")
    normalized = normalize_specific_data_collection_value(value)
    if isinstance(normalized, list) and normalized:
        entry = normalized[0]
        if isinstance(entry, dict):
            return entry
    if isinstance(normalized, dict):
        return normalized
    return {"type": "high-crime", "value": 0.35}


def specific_data_collection_path_segment(instruction_value: Optional[Any]) -> str:
    """
    Subfolder under ``specific_data_collection`` for ``instruction_value``.

    Uses the ``type`` field of the first normalized entry (or unique types for schedules).
    """
    val = instruction_value
    if val is None:
        val = INSTRUCTIONS["specific_data_collection"].get("placeholder_value", "default")
    if isinstance(val, list) and val and isinstance(val[0], list):
        tokens = []
        for slot in val:
            for entry in _iter_specific_data_collection_entries(slot):
                tokens.append(str(entry.get("type", "default")))
        unique = list(dict.fromkeys(tokens))
        if len(unique) == 1:
            return sanitize_path_segment(unique[0])
        return sanitize_path_segment("+".join(unique))
    tokens = [str(e.get("type", "default")) for e in _iter_specific_data_collection_entries(val)]
    if not tokens:
        return "default"
    unique = list(dict.fromkeys(tokens))
    if len(unique) == 1:
        return sanitize_path_segment(unique[0])
    return sanitize_path_segment("+".join(unique))


def _parse_loose_mid_path_visiting_string(text: str) -> Optional[List[dict]]:
    """
    Parse shell/CLI strings like ``[{worker_id: 8377-20080208, visit_area: [(3, 2)]}]``
    (no JSON quotes) into structured entries.
    """
    if not isinstance(text, str) or "worker_id" not in text:
        return None
    entries: List[dict] = []
    pattern = re.compile(
        r"worker_id:\s*([A-Za-z0-9-]+)\s*,\s*visit_area:\s*\[(.*?)\]",
        re.DOTALL,
    )
    for wid, area_blob in pattern.findall(text):
        coords = re.findall(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", area_blob)
        areas = [(int(x), int(y)) for x, y in coords]
        entries.append({"worker_id": wid, "visit_area": areas})
    return entries or None


def _iter_mid_path_visiting_entries(value: Any) -> Iterable[dict]:
    """
    Yield dict entries from mid_path_visiting values.

    Accepts:
      - ``[{"worker_id": "...", "visit_area": [...]}]`` (template wrapper list)
      - bare dict
      - per-problem schedule strings (loose or JSON/Python literal)
    """
    if value is None:
        return
    if isinstance(value, str):
        parsed = _parse_json_or_python_literal(value)
        if parsed is value:
            loose = _parse_loose_mid_path_visiting_string(value)
            if loose:
                for entry in loose:
                    yield entry
            return
        yield from _iter_mid_path_visiting_entries(parsed)
        return
    if isinstance(value, dict):
        yield value
        return
    if isinstance(value, list):
        for item in value:
            yield from _iter_mid_path_visiting_entries(item)
        return


def normalize_mid_path_visiting_value(value: Any) -> Any:
    """
    Coerce one mid_path_visiting template value into ``[{worker_id, visit_area}, ...]``.

    Per-problem *schedules* (list of values) should be normalized slot-by-slot via
    ``normalize_mid_path_visiting_schedule``.
    """
    if value is None:
        return None
    entries = list(_iter_mid_path_visiting_entries(value))
    if entries:
        return entries
    return value


def normalize_mid_path_visiting_schedule(value: Any) -> Any:
    """Normalize a per-problem instruction schedule or a single template value."""
    if value is None:
        return None
    if isinstance(value, list) and len(value) > 1:
        return [normalize_mid_path_visiting_value(slot) for slot in value]
    return normalize_mid_path_visiting_value(value)


def build_scenario_constraints(
    instruction_type: str,
    value: Optional[Any] = None,
) -> dict:
    """
    Translate an instruction into hard runtime constraints consumed by
    ``check_path_feasibility`` / ``draw_solution``.

    Returns a dict with:
        - ``blocked_area``: list of (x, y) tuples that must not be entered
        - ``visited_area_per_worker``: {worker_id: [(x, y), ...]} required mid-path cells
        - ``speed_reduction_ratio``: float multiplier applied to each worker's nominal speed
    """
    constraints = {
        "blocked_area": [],
        "visited_area_per_worker": {},
        "speed_reduction_ratio": 1.0,
    }

    if instruction_type not in INSTRUCTIONS:
        return constraints

    raw_val = value if value is not None else INSTRUCTIONS[instruction_type].get("placeholder_value")

    if instruction_type == "area_blocked":
        if isinstance(raw_val, (list, tuple)):
            constraints["blocked_area"] = [
                (int(c[0]), int(c[1])) for c in raw_val
                if isinstance(c, (list, tuple)) and len(c) >= 2
            ]

    elif instruction_type == "mid_path_visiting":
        for entry in _iter_mid_path_visiting_entries(raw_val):
            wid = str(entry.get("worker_id"))
            areas = entry.get("visit_area", []) or []
            constraints["visited_area_per_worker"][wid] = [
                (int(a[0]), int(a[1])) for a in areas
                if isinstance(a, (list, tuple)) and len(a) >= 2
            ]

    elif instruction_type == "bad_weather":
        try:
            constraints["speed_reduction_ratio"] = float(raw_val)
        except (TypeError, ValueError):
            pass

    return constraints


def get_worker_visited_area(scenario: dict, worker_id: str) -> list:
    """Helper: per-worker required mid-path cells from a scenario dict."""
    return list(scenario.get("visited_area_per_worker", {}).get(str(worker_id), []))


def format_instruction_text(
    instruction_type: str,
    value: Optional[Any] = None,
    *,
    worker_id: Optional[str] = None,
) -> str:
    """
    Render INSTRUCTIONS[instruction_type] into LLM-facing text.

    - Uses `value` for `{value}` in the template when provided; otherwise the entry's placeholder_value.
    - For ``mid_path_visiting``, pass ``worker_id`` to restrict the dict list to that worker's row (path planning).
    """
    if instruction_type not in INSTRUCTIONS:
        raise KeyError(
            f"Unknown instruction_type {instruction_type!r}; "
            f"expected one of {list(INSTRUCTIONS.keys())}"
        )
    entry = INSTRUCTIONS[instruction_type]
    template = entry["template"]
    raw_val = value if value is not None else entry.get("placeholder_value")
    if instruction_type == "specific_data_collection":
        raw_val = normalize_specific_data_collection_value(raw_val)
    if instruction_type == "mid_path_visiting":
        raw_val = normalize_mid_path_visiting_value(raw_val)

    if instruction_type == "mid_path_visiting" and worker_id is not None:
        entries = list(_iter_mid_path_visiting_entries(raw_val))
        filtered = [x for x in entries if str(x.get("worker_id")) == str(worker_id)]
        if not filtered:
            return (
                f"No coordinator-specified mid-path visit areas apply to worker {worker_id}. "
                "Plan your route using only baseline feasibility and preferences."
            )
        raw_val = filtered

    # Unused kwargs are ignored when template has no {value}
    return template.format(value=_stringify_instruction_value(raw_val))
