#!/bin/bash

# MAPUS Dynamic Instruction Experiment Runner
# Runs batch mode with per-problem instruction values (JSON list), per problem size.

set -e

# ============================================================================
# Configuration
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATASETS=("T-Drive")
SIZES=("small" "medium" "large")

PROBLEM_NUM=10
RESUME_NUM=0
# Non-empty: rerun only these 0-based problem indices (e.g. --problems 2 5 7)
PROBLEM_INDICES=()

INSTRUCTION="priority_area"

# Per-size maps: INSTRUCTION_VALUES_<size> — one JSON literal per problem index (0 .. PROBLEM_NUM-1).
# Add a new array when you add a size to SIZES.

INSTRUCTION_VALUES_small=(
    '[[5, 3]]'
    '[[2, 5]]'
    '[[4, 1]]'
    '[[2, 3], [4, 4]]'
    '[[5, 2]]'
    '[[2, 1]]'
    '[[5, 6]]'
    '[[5, 2]]'
    '[[7, 6]]'
    '[[1, 1], [2, 2]]'
)


INSTRUCTION_VALUES_medium=(
    '[[3, 7]]'
    '[[5, 10], [12, 2]]'
    '[[4, 8], [13, 10]]'
    '[[5, 3]]'
    '[[14, 8]]'
    '[[1, 3], [15, 5]]'
    '[[5, 6]]'
    '[[10, 10]]'
    '[[10, 6]]'
    '[[10, 14]]'
)

INSTRUCTION_VALUES_large=(
    '[[19, 11]]'
    '[[3, 6], [13, 13]]'
    '[[20, 6]]'
    '[[22, 8], [29, 8]]'
    '[[29, 25]]'
    '[[17, 17]]'
    '[[30, 2], [31, 10]]'
    '[[2, 25]]'
    '[[8, 29], [15, 27]]'
    '[[15, 15]]'
)

SKIP_COMBOS=()

# ============================================================================
# Helpers
# ============================================================================

build_instruction_values_json() {
    python3 - "$@" <<'PY'
import json
import sys

vals = []
for raw in sys.argv[1:]:
    try:
        vals.append(json.loads(raw))
    except json.JSONDecodeError:
        vals.append(raw)
print(json.dumps(vals))
PY
}

# Resolve INSTRUCTION_VALUES_<size> for the given scale; prints JSON list to stdout.
instruction_values_json_for_size() {
    local size="$1"
    local var_name="INSTRUCTION_VALUES_${size}"

    if ! eval "[ \"\${${var_name}+set}\" = set ]" 2>/dev/null; then
        echo "Error: ${var_name} is not defined (no instruction values for size '${size}')" >&2
        return 1
    fi

    local count=0
    eval "count=\${#${var_name}[@]}"
    if [ "$count" -lt "$PROBLEM_NUM" ]; then
        echo "Error: ${var_name} has ${count} entries but PROBLEM_NUM=$PROBLEM_NUM" >&2
        return 1
    fi

    # shellcheck disable=SC2086
    eval "build_instruction_values_json \"\${${var_name}[@]:0:${PROBLEM_NUM}}\""
}

# Single problem index: one JSON literal wrapped as a one-entry list for main.py.
instruction_value_json_for_problem() {
    local size="$1"
    local idx="$2"
    local var_name="INSTRUCTION_VALUES_${size}"

    if ! eval "[ \"\${${var_name}+set}\" = set ]" 2>/dev/null; then
        echo "Error: ${var_name} is not defined (no instruction values for size '${size}')" >&2
        return 1
    fi

    local count=0
    eval "count=\${#${var_name}[@]}"
    if [ "$idx" -lt 0 ] || [ "$idx" -ge "$count" ]; then
        echo "Error: problem index ${idx} out of range for ${var_name} (0 .. $((count - 1)))" >&2
        return 1
    fi

    # shellcheck disable=SC2086
    eval "build_instruction_values_json \"\${${var_name}[$idx]}\""
}

validate_problem_indices() {
    local idx
    for idx in "${PROBLEM_INDICES[@]}"; do
        if ! [[ "$idx" =~ ^[0-9]+$ ]]; then
            echo "Error: invalid problem index '${idx}' (must be non-negative integer)" >&2
            return 1
        fi
        if [ "$idx" -ge "$PROBLEM_NUM" ]; then
            echo "Error: problem index ${idx} >= PROBLEM_NUM ($PROBLEM_NUM)" >&2
            return 1
        fi
    done
}

# ============================================================================
# Parse command-line arguments
# ============================================================================

print_usage() {
    cat << EOF
Usage: $0 [OPTIONS]
Options:
  --problem-num N              Number of problems per combination (default: 10)
  --datasets D1 D2 ...         Specific datasets
  --sizes S1 S2 ...            Specific sizes
  --skip COMBO1 COMBO2 ...     Skip combinations (format: dataset/size)
  --resume N                   Resume from problem index N (default: 0); ignored if --problems is set
  --problems I1 I2 ...         Rerun only these 0-based problem indices (can be non-contiguous)
  --instruction KEY            Instruction scenario (see src/config.py)
  --instruction-value JSON     Single JSON list/scalar for all sizes (overrides per-size maps)
  --no-skip                    Don't skip any combinations
  --help                       Show this help message

Per-size values: define bash arrays INSTRUCTION_VALUES_<size> (e.g. INSTRUCTION_VALUES_medium).
Each array has one JSON literal per problem index. Length must be >= PROBLEM_NUM.

Examples:
  $0
  $0 --sizes large
  $0 --problems 2 5 7
  $0 --sizes medium --problems 0 9
  $0 --instruction-value '[[[7,7]],[[8,8]]]'
EOF
}

# If set, same JSON for every size (skips INSTRUCTION_VALUES_<size>).
INSTRUCTION_VALUE_JSON_OVERRIDE=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --problem-num)
            PROBLEM_NUM="$2"
            shift 2
            ;;
        --resume)
            RESUME_NUM="$2"
            shift 2
            ;;
        --problems)
            PROBLEM_INDICES=()
            shift
            while [[ $# -gt 0 ]] && [[ "$1" != --* ]]; do
                PROBLEM_INDICES+=("$1")
                shift
            done
            ;;
        --datasets)
            DATASETS=()
            shift
            while [[ $# -gt 0 ]] && [[ "$1" != --* ]]; do
                DATASETS+=("$1")
                shift
            done
            ;;
        --sizes)
            SIZES=()
            shift
            while [[ $# -gt 0 ]] && [[ "$1" != --* ]]; do
                SIZES+=("$1")
                shift
            done
            ;;
        --skip)
            shift
            while [[ $# -gt 0 ]] && [[ "$1" != --* ]]; do
                SKIP_COMBOS+=("$1")
                shift
            done
            ;;
        --no-skip)
            SKIP_COMBOS=()
            shift
            ;;
        --instruction)
            INSTRUCTION="$2"
            shift 2
            ;;
        --instruction-value)
            INSTRUCTION_VALUE_JSON_OVERRIDE="$2"
            shift 2
            ;;
        --help)
            print_usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            print_usage
            exit 1
            ;;
    esac
done

if [ ${#PROBLEM_INDICES[@]} -gt 0 ]; then
    if ! validate_problem_indices; then
        exit 1
    fi
fi

# ============================================================================
# Main experiment loop
# ============================================================================

FAILED=0
FAILED_COMBOS=()

echo "=========================================="
echo "MAPUS Dynamic Instruction Run"
echo "=========================================="
echo "Start: $(date)"
echo "Datasets: ${DATASETS[@]}"
echo "Sizes: ${SIZES[@]}"
echo "Problems per combo: $PROBLEM_NUM"
if [ ${#PROBLEM_INDICES[@]} -gt 0 ]; then
    echo "Rerun problem indices: ${PROBLEM_INDICES[*]}"
else
    echo "Resume from problem: $RESUME_NUM"
fi
if [ -n "$INSTRUCTION" ]; then
    echo "Instruction: $INSTRUCTION"
    if [ -n "$INSTRUCTION_VALUE_JSON_OVERRIDE" ]; then
        echo "Instruction values (override, all sizes): $INSTRUCTION_VALUE_JSON_OVERRIDE"
    else
        echo "Instruction values: per-size maps INSTRUCTION_VALUES_<size>"
        for size in "${SIZES[@]}"; do
            var_name="INSTRUCTION_VALUES_${size}"
            if eval "[ \"\${${var_name}+set}\" = set ]" 2>/dev/null; then
                count=0
                eval "count=\${#${var_name}[@]}"
                echo "  ${size}: ${count} entries (${var_name})"
            else
                echo "  ${size}: (missing ${var_name})"
            fi
        done
    fi
else
    echo "Instruction: (default from Config)"
fi
if [ ${#SKIP_COMBOS[@]} -gt 0 ]; then
    echo "Skipping: ${SKIP_COMBOS[@]}"
fi
echo "=========================================="
echo ""

for dataset in "${DATASETS[@]}"; do
    for size in "${SIZES[@]}"; do
        COMBO="${dataset}/${size}"

        skip=false
        for skip_combo in "${SKIP_COMBOS[@]}"; do
            if [ "$COMBO" = "$skip_combo" ]; then
                skip=true
                break
            fi
        done

        if [ "$skip" = true ]; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Skipping: $COMBO"
            continue
        fi

        MAIN_EXTRA_ARGS=()
        if [ -n "$INSTRUCTION" ]; then
            MAIN_EXTRA_ARGS+=(--instruction "$INSTRUCTION")
        fi

        run_batch_for_combo() {
            local problem_num="$1"
            local resume_num="$2"
            local instruction_json="$3"

            local batch_args=(
                --dataset "$dataset"
                --size "$size"
                --problem-num "$problem_num"
                --resume "$resume_num"
                --selection fairness
            )
            local extra=("${MAIN_EXTRA_ARGS[@]}")
            if [ -n "$instruction_json" ]; then
                extra+=(--instruction-value "$instruction_json")
            fi

            python scripts/main.py batch "${batch_args[@]}" "${extra[@]}"
        }

        if [ ${#PROBLEM_INDICES[@]} -gt 0 ]; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running: $COMBO (rerun ${#PROBLEM_INDICES[@]} problem(s))"
            combo_failed=false
            for pidx in "${PROBLEM_INDICES[@]}"; do
                if [ -n "$INSTRUCTION_VALUE_JSON_OVERRIDE" ]; then
                    p_instruction_json="$INSTRUCTION_VALUE_JSON_OVERRIDE"
                else
                    if ! p_instruction_json=$(instruction_value_json_for_problem "$size" "$pidx"); then
                        combo_failed=true
                        break
                    fi
                fi

                echo "  problem #${pidx}: instruction-value: $p_instruction_json"
                if run_batch_for_combo "$((pidx + 1))" "$pidx" "$p_instruction_json"; then
                    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✓ Completed: $COMBO problem #${pidx}"
                else
                    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✗ FAILED: $COMBO problem #${pidx}"
                    combo_failed=true
                fi
                echo ""
            done
            if [ "$combo_failed" = true ]; then
                FAILED=$((FAILED + 1))
                FAILED_COMBOS+=("$COMBO")
            fi
        else
            if [ -n "$INSTRUCTION_VALUE_JSON_OVERRIDE" ]; then
                INSTRUCTION_VALUE_JSON="$INSTRUCTION_VALUE_JSON_OVERRIDE"
            else
                if ! INSTRUCTION_VALUE_JSON=$(instruction_values_json_for_size "$size"); then
                    FAILED=$((FAILED + 1))
                    FAILED_COMBOS+=("$COMBO")
                    continue
                fi
            fi

            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running: $COMBO"
            echo "  instruction-value: $INSTRUCTION_VALUE_JSON"

            if run_batch_for_combo "$PROBLEM_NUM" "$RESUME_NUM" "$INSTRUCTION_VALUE_JSON"; then
                echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✓ Completed: $COMBO"
            else
                echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✗ FAILED: $COMBO"
                FAILED=$((FAILED + 1))
                FAILED_COMBOS+=("$COMBO")
            fi

            echo ""
        fi
    done
done

TOTAL_COMBOS=$((${#DATASETS[@]} * ${#SIZES[@]}))

echo "=========================================="
echo "Summary"
echo "=========================================="
echo "End: $(date)"
echo "Total combinations: $TOTAL_COMBOS"
echo "Failed: $FAILED"
if [ ${#FAILED_COMBOS[@]} -gt 0 ]; then
    echo "Failed combinations:"
    for combo in "${FAILED_COMBOS[@]}"; do
        echo "  - $combo"
    done
fi
echo "=========================================="

exit "$FAILED"
