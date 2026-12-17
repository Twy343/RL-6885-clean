#!/bin/bash
# Print the job graph by default. Only "full" submits simulations to Slurm.
set -euo pipefail
mode=${1:-plan}
if [[ "$mode" != plan && "$mode" != full ]] || [[ ! -f scripts/worker.sbatch ]]; then
    echo 'From the repository root, run bash scripts/reproduce.sh [plan|full]' >&2
    exit 2
fi

if [[ "$mode" == full ]]; then
    : "${REPORT_RUN:?choose a new absolute output path on shared storage}"
    : "${TRACE_ZIP:?set the absolute path to the UCI archive}"
    [[ "$REPORT_RUN" == /* && "$TRACE_ZIP" == /* && -f "$TRACE_ZIP" ]]
    mkdir "$REPORT_RUN"
    mkdir "$REPORT_RUN"/{stage,verify,logs,mpl}
    export REPORT_SOURCE="$REPORT_RUN/stage" MPLCONFIGDIR="$REPORT_RUN/mpl"
    export REPORT_ARCHIVE="$REPORT_SOURCE" COMPARISON_ARCHIVE="$REPORT_SOURCE"
    export FOLLOWUP_ARCHIVE="$REPORT_SOURCE"
fi

last_job=
submit_stage() {
    local dest=$1 worker=$2 action=$3 minutes=$4 id
    shift 4
    test -f "src/report_$worker.py"
    if [[ "$mode" == plan ]]; then
        echo "$dest $worker $action ${minutes}m $*"
        return
    fi
    export REPLAY_STAGE="$REPORT_RUN/$dest"
    local -a deps=()
    if [[ -n "$last_job" ]]; then
        deps=("--dependency=afterok:$last_job" --kill-on-invalid-dep=yes)
    fi
    id=$(sbatch --parsable --time="$minutes" --job-name="replay-$worker-$action" \
        --output="$REPORT_RUN/logs/%A_%a.out" "${deps[@]}" "$@" \
        scripts/worker.sbatch "$worker" "$action")
    last_job=${id%%;*}
    [[ "$last_job" =~ ^[0-9]+$ ]]
    echo "$last_job $dest $worker $action" | tee -a "$REPORT_RUN/jobs.txt"
}

for study in record prefix release overlap size traffic length h i j k; do
    worker=$study
    if [[ "$study" == record ]]; then worker=records; fi
    if [[ "$study" == traffic ]]; then submit_stage stage trace support 5; fi
    if [[ "$study" == j ]]; then
        # J is a paired reanalysis of the published H archive.
        submit_stage stage followup_control check 5
        submit_stage stage j report 5
        submit_stage verify j verify 5
        continue
    fi
    submit_stage stage "$worker" pilot 6
    for dest in stage verify; do
        action=report
        if [[ "$dest" == verify ]]; then action=verify; fi
        if [[ "$study" == prefix || "$study" == release ]]; then
            submit_stage "$dest" "$worker" sample 9 --array=0-7%2
        else
            panel_last=15
            test_last=7
            if [[ "$study" == traffic || "$study" == i ]]; then panel_last=7; fi
            if [[ "$study" == k ]]; then test_last=15; fi
            if [[ "$study" == length ]]; then submit_stage "$dest" length_model predict 5; fi
            submit_stage "$dest" "$worker" panel 12 --array="0-$panel_last%2"
            submit_stage "$dest" "$worker" freeze 6
            submit_stage "$dest" "$worker" test 12 --array="0-$test_last%2"
        fi
        if [[ "$study" == h || "$study" == i ]]; then
            submit_stage "$dest" bench_results "${study}_$action" 10
        else
            submit_stage "$dest" "${study}_results" "$action" 8
        fi
    done
    if [[ "$study" == size ]]; then submit_stage verify size_audit all 6; fi
done

submit_stage stage comparison_cost first 8
submit_stage stage comparison_cost second 8
submit_stage stage inventory final 8
submit_stage stage comparison_audit all 8
submit_stage stage followup_audit all 8
for worker in figures comparison_figures followup_figures; do
    submit_stage stage "$worker" all 12
done
