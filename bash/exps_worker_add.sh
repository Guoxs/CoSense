#!/bin/bash

# MAPUS Worker-Add Adaptation Experiment Runner
# Runs one or two newly joined workers per problem using per-problem JSON values.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATASETS=("T-Drive")
SIZES=("small" "medium" "large")
PROBLEM_NUM=10
RESUME_NUM=0
INSTRUCTION="worker_add"
SKIP_COMBOS=()

# One JSON object per problem index. Each new worker uses:
# {"worker_id": "...", "worker_info": [[origin_x, origin_y], [dest_x, dest_y], departure, arrival, speed]}
INSTRUCTION_VALUES_small=(
    '{"workers":[{"worker_id":"added-small-p0-a","worker_info":[[1,1],[3,3],1,6,1.0]}]}'
    '{"workers":[{"worker_id":"added-small-p1-a","worker_info":[[0,4],[2,5],1,6,1.0]},{"worker_id":"added-small-p1-b","worker_info":[[6,1],[4,2],2,7,1.0]}]}'
    '{"workers":[{"worker_id":"added-small-p2-a","worker_info":[[2,0],[5,2],1,6,1.0]}]}'
    '{"workers":[{"worker_id":"added-small-p3-a","worker_info":[[1,6],[3,4],1,7,1.0]},{"worker_id":"added-small-p3-b","worker_info":[[6,4],[4,5],2,7,1.0]}]}'
    '{"workers":[{"worker_id":"added-small-p4-a","worker_info":[[0,2],[3,3],1,6,1.0]}]}'
    '{"workers":[{"worker_id":"added-small-p5-a","worker_info":[[5,0],[7,2],1,7,1.0]},{"worker_id":"added-small-p5-b","worker_info":[[2,6],[4,4],2,7,1.0]}]}'
    '{"workers":[{"worker_id":"added-small-p6-a","worker_info":[[0,3],[3,5],1,6,1.0]}]}'
    '{"workers":[{"worker_id":"added-small-p7-a","worker_info":[[4,6],[6,4],1,7,1.0]},{"worker_id":"added-small-p7-b","worker_info":[[1,5],[3,3],2,7,1.0]}]}'
    '{"workers":[{"worker_id":"added-small-p8-a","worker_info":[[3,1],[5,3],1,6,1.0]}]}'
    '{"workers":[{"worker_id":"added-small-p9-a","worker_info":[[0,6],[2,4],1,6,1.0]},{"worker_id":"added-small-p9-b","worker_info":[[6,2],[4,3],2,7,1.0]}]}'
)

INSTRUCTION_VALUES_medium=(
    '{"workers":[{"worker_id":"added-medium-p0-a","worker_info":[[2,2],[5,5],1,12,1.0]}]}'
    '{"workers":[{"worker_id":"added-medium-p1-a","worker_info":[[1,10],[5,12],2,13,1.0]},{"worker_id":"added-medium-p1-b","worker_info":[[12,2],[9,5],3,14,1.0]}]}'
    '{"workers":[{"worker_id":"added-medium-p2-a","worker_info":[[6,1],[10,4],1,13,1.0]}]}'
    '{"workers":[{"worker_id":"added-medium-p3-a","worker_info":[[3,14],[6,10],2,14,1.0]},{"worker_id":"added-medium-p3-b","worker_info":[[13,8],[10,11],4,15,1.0]}]}'
    '{"workers":[{"worker_id":"added-medium-p4-a","worker_info":[[2,6],[6,8],1,12,1.0]}]}'
    '{"workers":[{"worker_id":"added-medium-p5-a","worker_info":[[11,1],[14,4],2,14,1.0]},{"worker_id":"added-medium-p5-b","worker_info":[[4,13],[7,10],3,15,1.0]}]}'
    '{"workers":[{"worker_id":"added-medium-p6-a","worker_info":[[0,4],[4,7],1,13,1.0]}]}'
    '{"workers":[{"worker_id":"added-medium-p7-a","worker_info":[[9,14],[12,10],2,14,1.0]},{"worker_id":"added-medium-p7-b","worker_info":[[2,9],[5,6],3,15,1.0]}]}'
    '{"workers":[{"worker_id":"added-medium-p8-a","worker_info":[[7,2],[10,6],1,14,1.0]}]}'
    '{"workers":[{"worker_id":"added-medium-p9-a","worker_info":[[1,12],[4,9],2,13,1.0]},{"worker_id":"added-medium-p9-b","worker_info":[[13,3],[10,6],3,15,1.0]}]}'
)

INSTRUCTION_VALUES_large=(
    '{"workers":[{"worker_id":"added-large-p0-a","worker_info":[[4,4],[9,8],2,25,1.0]}]}'
    '{"workers":[{"worker_id":"added-large-p1-a","worker_info":[[3,22],[9,24],3,27,1.0]},{"worker_id":"added-large-p1-b","worker_info":[[27,5],[22,9],4,28,1.0]}]}'
    '{"workers":[{"worker_id":"added-large-p2-a","worker_info":[[11,3],[16,7],2,26,1.0]}]}'
    '{"workers":[{"worker_id":"added-large-p3-a","worker_info":[[5,27],[10,21],3,28,1.0]},{"worker_id":"added-large-p3-b","worker_info":[[26,16],[21,20],5,30,1.0]}]}'
    '{"workers":[{"worker_id":"added-large-p4-a","worker_info":[[2,12],[8,16],2,25,1.0]}]}'
    '{"workers":[{"worker_id":"added-large-p5-a","worker_info":[[23,3],[28,8],3,29,1.0]},{"worker_id":"added-large-p5-b","worker_info":[[8,27],[13,22],4,30,1.0]}]}'
    '{"workers":[{"worker_id":"added-large-p6-a","worker_info":[[1,9],[7,14],2,27,1.0]}]}'
    '{"workers":[{"worker_id":"added-large-p7-a","worker_info":[[17,28],[22,22],3,29,1.0]},{"worker_id":"added-large-p7-b","worker_info":[[4,18],[9,13],4,30,1.0]}]}'
    '{"workers":[{"worker_id":"added-large-p8-a","worker_info":[[14,4],[19,10],2,28,1.0]}]}'
    '{"workers":[{"worker_id":"added-large-p9-a","worker_info":[[3,24],[8,19],3,27,1.0]},{"worker_id":"added-large-p9-b","worker_info":[[26,6],[21,11],4,30,1.0]}]}'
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

Runs worker-add adaptation experiments on T-Drive small, medium, and large problems.

Options:
  --problem-num N              Problems per dataset/size (default: 10)
  --datasets D1 D2 ...         Specific datasets
  --sizes S1 S2 ...            Specific sizes
  --skip DATASET/SIZE ...      Skip combinations
  --resume N                   Resume from problem index N (default: 0)
  --instruction KEY            Override instruction scenario (default: worker_add)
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
echo "MAPUS Worker-Add Adaptation Run"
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
