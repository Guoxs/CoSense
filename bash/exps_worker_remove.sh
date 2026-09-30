#!/bin/bash

# MAPUS Worker-Remove Adaptation Experiment Runner
# Removes one or two workers selected by the corresponding default experiment.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATASETS=("T-Drive")
SIZES=("small" "medium" "large")
PROBLEM_NUM=10
RESUME_NUM=0
INSTRUCTION="worker_remove"
SKIP_COMBOS=()

# Worker IDs are taken from the first one or two selected_workers in the
# matching T-Drive default result for each problem index.
INSTRUCTION_VALUES_small=(
    '{"worker_ids":["1779-20080207"]}'
    '{"worker_ids":["5358-20080206","4948-20080206"]}'
    '{"worker_ids":["2355-20080206"]}'
    '{"worker_ids":["7638-20080208","4805-20080208"]}'
    '{"worker_ids":["2330-20080206"]}'
    '{"worker_ids":["3749-20080208","8894-20080208"]}'
    '{"worker_ids":["7696-20080206"]}'
    '{"worker_ids":["2355-20080206","9744-20080206"]}'
    '{"worker_ids":["3532-20080208"]}'
    '{"worker_ids":["7420-20080208","6000-20080208"]}'
)

INSTRUCTION_VALUES_medium=(
    '{"worker_ids":["3517-20080206"]}'
    '{"worker_ids":["6547-20080208","9745-20080208"]}'
    '{"worker_ids":["1802-20080202"]}'
    '{"worker_ids":["566-20080206","5332-20080206"]}'
    '{"worker_ids":["8444-20080206"]}'
    '{"worker_ids":["4476-20080206","932-20080206"]}'
    '{"worker_ids":["1774-20080206"]}'
    '{"worker_ids":["3762-20080207","4166-20080207"]}'
    '{"worker_ids":["10109-20080207"]}'
    '{"worker_ids":["2254-20080206","6009-20080206"]}'
)

INSTRUCTION_VALUES_large=(
    '{"worker_ids":["6111-20080206"]}'
    '{"worker_ids":["1737-20080206","4770-20080206"]}'
    '{"worker_ids":["6822-20080204"]}'
    '{"worker_ids":["2493-20080204","7059-20080204"]}'
    '{"worker_ids":["6891-20080208"]}'
    '{"worker_ids":["515-20080204","1114-20080204"]}'
    '{"worker_ids":["1662-20080205"]}'
    '{"worker_ids":["8791-20080206","8713-20080206"]}'
    '{"worker_ids":["988-20080208"]}'
    '{"worker_ids":["8169-20080204","6788-20080204"]}'
)

build_instruction_values_json() {
    python - "$@" <<'PY'
import json
import sys
print(json.dumps([json.loads(raw) for raw in sys.argv[1:]]))
PY
}

instruction_values_json_for_size() {
    local size="$1"
    local var_name="INSTRUCTION_VALUES_${size}"
    if ! eval "[ \"\${${var_name}+set}\" = set ]" 2>/dev/null; then
        echo "Error: ${var_name} is not defined for size '${size}'" >&2
        return 1
    fi
    local count=0
    eval "count=\${#${var_name}[@]}"
    if [ "$count" -lt "$PROBLEM_NUM" ]; then
        echo "Error: ${var_name} has ${count} entries but PROBLEM_NUM=$PROBLEM_NUM" >&2
        return 1
    fi
    eval "build_instruction_values_json \"\${${var_name}[@]:0:${PROBLEM_NUM}}\""
}

print_usage() {
    cat <<EOF
Usage: $0 [OPTIONS]

Runs worker-remove adaptation experiments on T-Drive small, medium, and large problems.

Options:
  --problem-num N              Problems per dataset/size (default: 10)
  --datasets D1 D2 ...         Specific datasets
  --sizes S1 S2 ...            Specific sizes
  --skip DATASET/SIZE ...      Skip combinations
  --resume N                   Resume from problem index N (default: 0)
  --instruction KEY            Override instruction scenario (default: worker_remove)
  --instruction-value JSON     Override all per-size instruction-value schedules
  --no-skip                    Don't skip any combinations
  --help                       Show this help
EOF
}

INSTRUCTION_VALUE_JSON_OVERRIDE=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --problem-num) PROBLEM_NUM="$2"; shift 2 ;;
        --resume) RESUME_NUM="$2"; shift 2 ;;
        --datasets)
            DATASETS=(); shift
            while [[ $# -gt 0 && "$1" != --* ]]; do DATASETS+=("$1"); shift; done
            ;;
        --sizes)
            SIZES=(); shift
            while [[ $# -gt 0 && "$1" != --* ]]; do SIZES+=("$1"); shift; done
            ;;
        --skip)
            shift
            while [[ $# -gt 0 && "$1" != --* ]]; do SKIP_COMBOS+=("$1"); shift; done
            ;;
        --no-skip) SKIP_COMBOS=(); shift ;;
        --instruction) INSTRUCTION="$2"; shift 2 ;;
        --instruction-value) INSTRUCTION_VALUE_JSON_OVERRIDE="$2"; shift 2 ;;
        --help) print_usage; exit 0 ;;
        *) echo "Unknown option: $1"; print_usage; exit 1 ;;
    esac
done

FAILED=0
FAILED_COMBOS=()
echo "=========================================="
echo "MAPUS Worker-Remove Adaptation Run"
echo "Datasets: ${DATASETS[*]}"
echo "Sizes: ${SIZES[*]}"
echo "Problems per combo: $PROBLEM_NUM"
echo "Instruction: $INSTRUCTION"
echo "=========================================="

for dataset in "${DATASETS[@]}"; do
    for size in "${SIZES[@]}"; do
        combo="${dataset}/${size}"
        if [[ " ${SKIP_COMBOS[*]} " == *" ${combo} "* ]]; then
            echo "Skipping: $combo"
            continue
        fi
        if [ -n "$INSTRUCTION_VALUE_JSON_OVERRIDE" ]; then
            instruction_value_json="$INSTRUCTION_VALUE_JSON_OVERRIDE"
        elif ! instruction_value_json=$(instruction_values_json_for_size "$size"); then
            FAILED=$((FAILED + 1)); FAILED_COMBOS+=("$combo"); continue
        fi

        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running: $combo"
        echo "  instruction-value: $instruction_value_json"
        if python scripts/main.py batch \
            --dataset "$dataset" \
            --size "$size" \
            --problem-num "$PROBLEM_NUM" \
            --resume "$RESUME_NUM" \
            --selection fairness \
            --instruction "$INSTRUCTION" \
            --instruction-value "$instruction_value_json"; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Completed: $combo"
        else
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] FAILED: $combo"
            FAILED=$((FAILED + 1)); FAILED_COMBOS+=("$combo")
        fi
        echo ""
    done
done

echo "=========================================="
echo "Failed: $FAILED"
if [ ${#FAILED_COMBOS[@]} -gt 0 ]; then printf 'Failed combinations: %s\n' "${FAILED_COMBOS[*]}"; fi
exit "$FAILED"
