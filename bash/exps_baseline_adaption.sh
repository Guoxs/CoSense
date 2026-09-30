#!/usr/bin/env bash

# Run configurable MAPUS baselines under all adaptation scenarios.
# By default this script runs only SingleLLM. Use --methods to select any subset
# of RN, TVPG, TCPG, MSA, GraphDP, TradMAPUS (MAS), and SingleLLM.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET="T-Drive"
SIZES=("small" "medium" "large")
SCENARIOS=(
    "area_blocked"
    "mid_path_visiting"
    "worker_add"
    "worker_remove"
    "priority_area"
    "high-crime"
    "low-economic"
    "vegetation-area"
)
METHODS=("SingleLLM")
VALID_METHODS=("RN" "TVPG" "TCPG" "MSA" "GraphDP" "TradMAPUS" "SingleLLM")
PROBLEM_NUM=10
RUN_DEFAULT=false
OVERWRITE=false
LLM_MODEL=""
LLM_TEMPERATURE=""
LLM_MAX_TOKENS=""

contains() {
    local needle="$1"
    shift
    local value
    for value in "$@"; do
        [[ "$value" == "$needle" ]] && return 0
    done
    return 1
}

validate_values() {
    local label="$1"
    shift
    local value
    for value in "$@"; do
        if ! contains "$value" "${VALID_METHODS[@]}"; then
            echo "Error: unsupported ${label} '${value}'." >&2
            return 1
        fi
    done
}

print_usage() {
    cat <<EOF
Usage: $0 [OPTIONS]

Runs selected baselines across the eight adaptation scenarios:
  area_blocked, mid_path_visiting, worker_add, worker_remove, priority_area,
  high-crime, low-economic, vegetation-area.

By default it runs only SingleLLM and reuses its existing default validation
results from outputs/single_llm/T-Drive. Selected non-LLM methods are first
evaluated on the default validation problems, then all requested methods are
evaluated in every requested adaptation scenario.

Methods:
  RN, TVPG, TCPG, MSA, GraphDP, TradMAPUS, SingleLLM

Options:
  --python PATH                 Python command/path (default: PYTHON_BIN or python)
  --dataset DATASET             Dataset (default: T-Drive)
  --sizes S1 S2 ...             Sizes to run (default: small medium large)
  --scenarios S1 S2 ...         Scenarios to run (default: all eight)
  --methods M1 M2 ...           Baselines to run (default: SingleLLM)
  --problem-num N               Validation instances per size (default: 10)
  --skip-default                Do not run default baselines for selected non-LLM methods
  --overwrite                   Recompute completed adaptation results for selected methods
  --llm-model MODEL             Override MAPUS_MODEL for SingleLLM
  --llm-temperature VALUE       SingleLLM adaptation temperature (default: 0.8)
  --llm-max-tokens N            SingleLLM adaptation max tokens (default: 4096)
  --help                        Show this help

Examples:
  $0
  $0 --methods RN TVPG TCPG MSA GraphDP TradMAPUS
  $0 --methods RN SingleLLM --scenarios area_blocked worker_remove --sizes small
  PYTHON_BIN=/path/to/python $0 --skip-default --methods SingleLLM --sizes large
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --python) PYTHON_BIN="$2"; shift 2 ;;
        --dataset) DATASET="$2"; shift 2 ;;
        --problem-num) PROBLEM_NUM="$2"; shift 2 ;;
        --sizes)
            SIZES=(); shift
            while [[ $# -gt 0 && "$1" != --* ]]; do SIZES+=("$1"); shift; done
            ;;
        --scenarios)
            SCENARIOS=(); shift
            while [[ $# -gt 0 && "$1" != --* ]]; do SCENARIOS+=("$1"); shift; done
            ;;
        --methods)
            METHODS=(); shift
            while [[ $# -gt 0 && "$1" != --* ]]; do METHODS+=("$1"); shift; done
            ;;
        --skip-default) RUN_DEFAULT=false; shift ;;
        --overwrite) OVERWRITE=true; shift ;;
        --llm-model) LLM_MODEL="$2"; shift 2 ;;
        --llm-temperature) LLM_TEMPERATURE="$2"; shift 2 ;;
        --llm-max-tokens) LLM_MAX_TOKENS="$2"; shift 2 ;;
        --help) print_usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; print_usage; exit 1 ;;
    esac
done

if ! [[ "$PROBLEM_NUM" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: --problem-num must be a positive integer." >&2
    exit 1
fi
if [[ ${#SIZES[@]} -eq 0 || ${#SCENARIOS[@]} -eq 0 || ${#METHODS[@]} -eq 0 ]]; then
    echo "Error: at least one size, scenario, and method are required." >&2
    exit 1
fi
if ! validate_values "method" "${METHODS[@]}"; then exit 1; fi
if ! "$PYTHON_BIN" --version >/dev/null 2>&1; then
    echo "Error: Python is unavailable through '$PYTHON_BIN'." >&2
    echo "Set PYTHON_BIN or pass --python with the interpreter available to this Bash environment." >&2
    exit 1
fi

LLM_ARGS=()
if contains "SingleLLM" "${METHODS[@]}"; then
    # Config loads .env and validates credentials without exposing their values.
    if ! "$PYTHON_BIN" -c "from src.config import Config; Config().llm.apply_env()" >/dev/null; then
        echo "Error: SingleLLM requires valid MAPUS_API_KEY and MAPUS_BASE_URL." >&2
        echo "Set them in .env or export them before running this script." >&2
        exit 1
    fi
    if [[ -n "$LLM_MODEL" ]]; then LLM_ARGS+=(--llm-model "$LLM_MODEL"); fi
    if [[ -n "$LLM_TEMPERATURE" ]]; then LLM_ARGS+=(--llm-temperature "$LLM_TEMPERATURE"); fi
    if [[ -n "$LLM_MAX_TOKENS" ]]; then LLM_ARGS+=(--llm-max-tokens "$LLM_MAX_TOKENS"); fi
elif [[ -n "$LLM_MODEL$LLM_TEMPERATURE$LLM_MAX_TOKENS" ]]; then
    echo "Warning: --llm-* options are ignored because SingleLLM is not selected." >&2
fi

LEGACY_METHODS=()
for method in "${METHODS[@]}"; do
    [[ "$method" != "SingleLLM" ]] && LEGACY_METHODS+=("$method")
done

if contains "SingleLLM" "${METHODS[@]}"; then
    MISSING_DEFAULT_RESULTS=()
    for size in "${SIZES[@]}"; do
        for ((problem_idx = 0; problem_idx < PROBLEM_NUM; problem_idx++)); do
            problem_dir="outputs/single_llm/${DATASET}/${size}/problem_${problem_idx}"
            if [[ ! -f "$problem_dir/result.json" && ! -f "$problem_dir/llm_summary.txt" ]]; then
                MISSING_DEFAULT_RESULTS+=("$problem_dir/{result.json,llm_summary.txt}")
            fi
        done
    done
    if [[ ${#MISSING_DEFAULT_RESULTS[@]} -gt 0 ]]; then
        echo "Error: default SingleLLM results are missing; the first expected output is:" >&2
        echo "  ${MISSING_DEFAULT_RESULTS[0]}" >&2
        echo "Run the default SingleLLM baseline first, then rerun this script." >&2
        exit 1
    fi
fi

COMMON_ADAPT_ARGS=(
    --dataset "$DATASET"
    --sizes "${SIZES[@]}"
    --problem-num "$PROBLEM_NUM"
)
if [[ "$OVERWRITE" == true ]]; then COMMON_ADAPT_ARGS+=(--overwrite); fi

FAILED_SCENARIOS=()

echo "=========================================="
echo "MAPUS Baseline Adaptation Experiments"
echo "Dataset: $DATASET"
echo "Sizes: ${SIZES[*]}"
echo "Methods: ${METHODS[*]}"
echo "Scenarios: ${SCENARIOS[*]}"
echo "Validation instances per size: $PROBLEM_NUM"
echo "Run default non-LLM baselines: $RUN_DEFAULT"
if contains "SingleLLM" "${METHODS[@]}"; then
    echo "SingleLLM default: reuse outputs/single_llm/${DATASET}/<size>/"
fi
echo "Python: $PYTHON_BIN"
echo "=========================================="

if [[ "$RUN_DEFAULT" == true && ${#LEGACY_METHODS[@]} -gt 0 ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running default non-LLM baselines: ${LEGACY_METHODS[*]}"
    for size in "${SIZES[@]}"; do
        if ! "$PYTHON_BIN" scripts/baselines_comparison.py \
            --dataset "$DATASET" \
            --size "$size" \
            --mode validation \
            --problem-num "$PROBLEM_NUM" \
            --methods "${LEGACY_METHODS[@]}" \
            --seed 2026; then
            echo "Default baseline run failed for ${DATASET}/${size}; adaptation runs are skipped because TIR/RCU/RCC require default results." >&2
            exit 1
        fi
    done
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Default non-LLM baselines completed"
elif contains "SingleLLM" "${METHODS[@]}"; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Reusing existing default SingleLLM results"
fi

for scenario in "${SCENARIOS[@]}"; do
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running scenario: $scenario"
    scenario_failed=false

    if [[ ${#LEGACY_METHODS[@]} -gt 0 ]]; then
        if ! "$PYTHON_BIN" scripts/baseline_adaption_exps.py \
            --scenario "$scenario" \
            "${COMMON_ADAPT_ARGS[@]}" \
            --methods "${LEGACY_METHODS[@]}" \
            --output "outputs/baselines"; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] FAILED traditional baselines: $scenario" >&2
            scenario_failed=true
        fi
    fi

    if contains "SingleLLM" "${METHODS[@]}"; then
        if ! "$PYTHON_BIN" scripts/baseline_adaption_exps.py \
            --scenario "$scenario" \
            "${COMMON_ADAPT_ARGS[@]}" \
            --methods SingleLLM \
            --output "outputs/single_llm" \
            "${LLM_ARGS[@]}"; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] FAILED SingleLLM: $scenario" >&2
            scenario_failed=true
        fi
    fi

    if [[ "$scenario_failed" == true ]]; then
        FAILED_SCENARIOS+=("$scenario")
    else
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Completed scenario: $scenario"
    fi
done

echo "=========================================="
echo "Baseline adaptation experiments finished."
if [[ ${#LEGACY_METHODS[@]} -gt 0 ]]; then
    echo "Traditional adaptation results: outputs/baselines/${DATASET}/adaption/<scenario>/"
    echo "Default non-LLM results: outputs/baselines/${DATASET}/<size>/"
fi
if contains "SingleLLM" "${METHODS[@]}"; then
    echo "SingleLLM adaptation logs/results: outputs/single_llm/${DATASET}/adaption/<scenario>/"
    echo "Default SingleLLM results: outputs/single_llm/${DATASET}/<size>/"
fi
if [[ ${#FAILED_SCENARIOS[@]} -gt 0 ]]; then
    printf 'Failed scenarios: %s\n' "${FAILED_SCENARIOS[*]}" >&2
    exit ${#FAILED_SCENARIOS[@]}
fi
echo "All requested scenarios completed successfully."
