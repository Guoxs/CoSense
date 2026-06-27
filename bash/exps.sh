#!/bin/bash

# MAPUS Experiment Runner
# Runs coordinator agent across multiple datasets and problem sizes

set -e

# ============================================================================
# Configuration
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Datasets to run (all 5)
DATASETS=("T-Drive")

# Problem sizes to run
SIZES=("small")

# Number of problems per dataset-size combination
PROBLEM_NUM=10

RESUME_NUM=0

# Non-empty: rerun only these 0-based problem indices (e.g. --problems 2 5 7)
PROBLEM_INDICES=()

# Instruction scenario (see INSTRUCTIONS in src/config.py). Empty = use Config default (typically "default").
INSTRUCTION="specific_data_collection"
# Optional JSON for template {value} (e.g. '"high-crime"' or '[[4,3]]' or '0.5'). Empty = use placeholder in config.
# INSTRUCTION_VALUE='[{"type": "high-crime", "value": 0.05}]'

INSTRUCTION_VALUE='[{"type": "land-use", "value": "vegetation_area"}]'

# Skip combinations (already completed)
SKIP_COMBOS=()

# ============================================================================
# Helpers
# ============================================================================

instruction_value_for_problem() {
    local idx="$1"
    python3 - "$idx" "$PROBLEM_NUM" "$INSTRUCTION_VALUE" <<'PY'
import json
import sys

def is_coord_pair(v):
    return isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v)

def is_per_problem_schedule(val, num_problems):
    if not isinstance(val, list) or num_problems <= 0:
        return False
    if len(val) != num_problems:
        return False
    if num_problems == 1:
        return not is_coord_pair(val[0])
    return not all(is_coord_pair(v) for v in val)

idx = int(sys.argv[1])
num_problems = int(sys.argv[2])
raw = sys.argv[3]
val = json.loads(raw)
if is_per_problem_schedule(val, num_problems):
    print(json.dumps(val[idx]))
else:
    print(json.dumps(val))
PY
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
  --datasets D1 D2 ...         Specific datasets (default: all 5)
  --sizes S1 S2 ...            Specific sizes (default: medium large)
  --skip COMBO1 COMBO2 ...     Skip specific combinations (format: dataset/size)
  --resume N                   Resume from problem N (default: 0); ignored if --problems is set
  --problems I1 I2 ...         Rerun only these 0-based problem indices (can be non-contiguous)
  --instruction KEY             Instruction scenario: default, more_specific_data, area_blocked,
                                priority_area, add_mid_path_area, bad_weather (see src/config.py)
  --instruction-value JSON      Optional JSON literal for template {value} (quoted for shell)
  --no-skip                    Don't skip any combinations
  --help                       Show this help message

Examples:
  $0                                      # Run medium/large, skip small
  $0 --no-skip                            # Run all without skipping
  $0 --sizes small                        # Add small back in
  $0 --datasets T-Drive --sizes medium    # Only T-Drive/medium
  $0 --problems 2 5 7                     # Rerun problems 2, 5, 7 and merge into batch_summary.json
  $0 --instruction area_blocked --instruction-value '[[7,7]]'
  $0 --instruction bad_weather --instruction-value '0.5'
EOF
}

# Extra args forwarded to scripts/main.py batch (instruction)
MAIN_EXTRA_ARGS=()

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
            INSTRUCTION_VALUE="$2"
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

if [ -n "$INSTRUCTION" ]; then
    MAIN_EXTRA_ARGS+=(--instruction "$INSTRUCTION")
fi
if [ -n "$INSTRUCTION_VALUE" ]; then
    MAIN_EXTRA_ARGS+=(--instruction-value "$INSTRUCTION_VALUE")
fi

# ============================================================================
# Main experiment loop
# ============================================================================

FAILED=0
FAILED_COMBOS=()

echo "=========================================="
echo "MAPUS Experiment Run"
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
    if [ -n "$INSTRUCTION_VALUE" ]; then
        echo "Instruction value: $INSTRUCTION_VALUE"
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

        # Check if this combo should be skipped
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
            local extra=()
            if [ -n "$INSTRUCTION" ]; then
                extra+=(--instruction "$INSTRUCTION")
            fi
            if [ -n "$instruction_json" ]; then
                extra+=(--instruction-value "$instruction_json")
            elif [ -n "$INSTRUCTION_VALUE" ]; then
                extra+=(--instruction-value "$INSTRUCTION_VALUE")
            fi

            python scripts/main.py batch "${batch_args[@]}" "${extra[@]}"
        }

        if [ ${#PROBLEM_INDICES[@]} -gt 0 ]; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running: $COMBO (rerun ${#PROBLEM_INDICES[@]} problem(s))"
            combo_failed=false
            for pidx in "${PROBLEM_INDICES[@]}"; do
                if [ -n "$INSTRUCTION_VALUE" ]; then
                    if ! p_instruction_json=$(instruction_value_for_problem "$pidx"); then
                        combo_failed=true
                        break
                    fi
                else
                    p_instruction_json=""
                fi

                if [ -n "$p_instruction_json" ]; then
                    echo "  problem #${pidx}: instruction-value: $p_instruction_json"
                else
                    echo "  problem #${pidx}"
                fi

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
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running: $COMBO"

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
        fi
    done
done

# ============================================================================
# Summary
# ============================================================================

TOTAL_COMBOS=$((${#DATASETS[@]} * ${#SIZES[@]}))

echo "=========================================="
echo "Summary"
echo "=========================================="
echo "End: $(date)"
echo "Total combinations: $TOTAL_COMBOS"
echo "Skipped: ${#SKIP_COMBOS[@]}"
echo "Executed: $((TOTAL_COMBOS - ${#SKIP_COMBOS[@]}))"
echo "Failed: $FAILED"

if [ ${#FAILED_COMBOS[@]} -gt 0 ]; then
    echo ""
    echo "Failed combinations:"
    for combo in "${FAILED_COMBOS[@]}"; do
        echo "  - $combo"
    done
fi

echo "=========================================="

exit "$FAILED"
