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

INSTRUCTION="mid_path_visiting"

# Per-size maps: INSTRUCTION_VALUES_<size> — one JSON literal per problem index (0 .. PROBLEM_NUM-1).
# Add a new array when you add a size to SIZES.

INSTRUCTION_VALUES_small=(
    "[{'worker_id': '4344-20080207', 'visit_area': [(5, 1), (4, 1)]}]"
    "[{'worker_id': '5326-20080206', 'visit_area': [(2, 2), (2, 1)]}]"
    "[{'worker_id': '5618-20080206', 'visit_area': [(1, 4)]}]"
    "[{'worker_id': '8377-20080208', 'visit_area': [(3, 2)]}]"
    "[{'worker_id': '2330-20080206', 'visit_area': [(5, 0)]}]"
    "[{'worker_id': '8278-20080208', 'visit_area': [(4, 2), (4, 3)]}]"
    "[{'worker_id': '4946-20080206', 'visit_area': [(0, 3), (1, 3)]}]"
    "[{'worker_id': '2518-20080206', 'visit_area': [(4, 4)]}]"
    "[{'worker_id': '1774-20080208', 'visit_area': [(5, 0)]}]"
    "[{'worker_id': '6463-20080208', 'visit_area': [(4, 1)]}]"
)



INSTRUCTION_VALUES_medium=(
    "[{'worker_id': '7750-20080206', 'visit_area': [(2, 11), (3, 11)]}]"
    "[{'worker_id': '6011-20080208', 'visit_area': [(6, 14), (8, 14)]}]"
    "[{'worker_id': '9389-20080202', 'visit_area': [(3, 5)]}]"
    "[{'worker_id': '268-20080206', 'visit_area': [(13, 10)]}]"
    "[{'worker_id': '8558-20080206', 'visit_area': [(6, 8), (4, 8)]}]"
    "[{'worker_id': '7591-20080206', 'visit_area': [(7, 6)]}]"
    "[{'worker_id': '1774-20080206', 'visit_area': [(3, 2)]}]"
    "[{'worker_id': '311-20080207', 'visit_area': [(2, 10), (4, 10)]}]"
    "[{'worker_id': '5950-20080207', 'visit_area': [(2, 1)]}]"
    "[{'worker_id': '10100-20080206', 'visit_area': [(5, 12)]}]"
)

INSTRUCTION_VALUES_large=(
    "[{'worker_id': '5535-20080206', 'visit_area': [(19, 4)]}]"
    "[{'worker_id': '4770-20080206', 'visit_area': [(1, 1)]}]"
    "[{'worker_id': '3534-20080204', 'visit_area': [(17, 1), (17, 3)]}]"
    "[{'worker_id': '2251-20080204', 'visit_area': [(8, 5)]}]"
    "[{'worker_id': '6891-20080208', 'visit_area': [(2, 8)]}]"
    "[{'worker_id': '1550-20080204', 'visit_area': [(20, 6), (27, 8)]}]"
    "[{'worker_id': '6182-20080205', 'visit_area': [(0, 26), (6, 22)]}]"
    "[{'worker_id': '8791-20080206', 'visit_area': [(2, 13)]}]"
    "[{'worker_id': '3935-20080208', 'visit_area': [(29, 15), (25, 15)]}]"
    "[{'worker_id': '3628-20080204', 'visit_area': [(15, 7)]}]"
)

SKIP_COMBOS=()

# ============================================================================
# Helpers
# ============================================================================

build_instruction_values_json() {
    python3 - "$@" <<'PY'
import ast
import json
import sys

vals = []
for raw in sys.argv[1:]:
    try:
        vals.append(json.loads(raw))
    except json.JSONDecodeError:
        try:
            vals.append(ast.literal_eval(raw))
        except (SyntaxError, ValueError):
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
  --resume N                   Resume from problem index N (default: 0)
  --instruction KEY            Instruction scenario (see src/config.py)
  --instruction-value JSON     Single JSON list/scalar for all sizes (overrides per-size maps)
  --no-skip                    Don't skip any combinations
  --help                       Show this help message

Per-size values: define bash arrays INSTRUCTION_VALUES_<size> (e.g. INSTRUCTION_VALUES_medium).
Each array has one JSON literal per problem index. Length must be >= PROBLEM_NUM.

Examples:
  $0
  $0 --sizes large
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
echo "Resume from problem: $RESUME_NUM"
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

        if [ -n "$INSTRUCTION_VALUE_JSON_OVERRIDE" ]; then
            INSTRUCTION_VALUE_JSON="$INSTRUCTION_VALUE_JSON_OVERRIDE"
        else
            if ! INSTRUCTION_VALUE_JSON=$(instruction_values_json_for_size "$size"); then
                FAILED=$((FAILED + 1))
                FAILED_COMBOS+=("$COMBO")
                continue
            fi
        fi

        MAIN_EXTRA_ARGS=()
        if [ -n "$INSTRUCTION" ]; then
            MAIN_EXTRA_ARGS+=(--instruction "$INSTRUCTION")
        fi
        if [ -n "$INSTRUCTION_VALUE_JSON" ]; then
            MAIN_EXTRA_ARGS+=(--instruction-value "$INSTRUCTION_VALUE_JSON")
        fi

        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running: $COMBO"
        echo "  instruction-value: $INSTRUCTION_VALUE_JSON"

        if python scripts/main.py batch \
            --dataset "$dataset" \
            --size "$size" \
            --problem-num "$PROBLEM_NUM" \
            --resume "$RESUME_NUM" \
            --selection fairness \
            "${MAIN_EXTRA_ARGS[@]}"; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✓ Completed: $COMBO"
        else
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✗ FAILED: $COMBO"
            FAILED=$((FAILED + 1))
            FAILED_COMBOS+=("$COMBO")
        fi

        echo ""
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

