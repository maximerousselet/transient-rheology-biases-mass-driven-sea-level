#!/usr/bin/env bash
# One command per operational stage; numerical work belongs to library APIs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
stage=${1:-help}
if [[ $stage == help || $stage == --help || $stage == -h ]]; then
    echo "Usage: bash $0 {grace|check|coarse|reference|intermediate|full} [options]"
    echo 'Options: --backend parallel|slurm --workers N --grace-solution CSR|GFZ|JPL|ITSG|MSSA|UNIFORM'
    echo '         --mode trend|monthly --pipeline ddk5|mssa|both --grace-stage ddk5|both'
    echo '         --prompt-credentials --runtime-only --data-root PATH --end-date YYYY-MM-DD'
    echo '         --foreground --regenerate --mantle-alpha 0.13'
    echo '         --status [--progress] --walltime TIME --coordinator-walltime TIME'
    echo '         --reuse-intermediate PATH (full only; completed scalar exports)'
    exit 0
fi
shift
settings=${LOAD_WORKFLOW_SETTINGS:-python_scripts/load_workflow.env}
[[ ! -f "$settings" ]] || source "$settings"
RUN_NAME=${RUN_NAME:-load-study-v1}
backend=parallel
workers=${LOCAL_WORKERS:-12}
mantle_alpha=0.13
solution=MSSA
mode=trend
pipeline=ddk5
grace_stage=ddk5
end_date=2026-05-31
runtime_only=false
foreground=true
foreground_requested=false
explicit_data=false
regenerate=false
status_only=false
progress_only=false
reuse_intermediate=()
walltime_override=
coordinator_walltime_override=
credentials=()
case "$stage" in
    local-tests) stage=coarse ;;
    cluster-tests) stage=coarse; backend=slurm; runtime_only=true; foreground=false ;;
    cluster-intermediate) stage=intermediate; backend=slurm; runtime_only=true; foreground=false ;;
    cluster-full) stage=full; backend=slurm; runtime_only=true; foreground=false ;;
esac
while [[ $# -gt 0 ]]; do
    case "$1" in
        --reuse-intermediate)
            [[ $stage == full && $# -ge 2 && -n "$2" && "$2" != --* ]] || {
                echo '--reuse-intermediate requires a path and the full stage.' >&2; exit 2;
            }
            reuse_intermediate=(--reuse-intermediate "$2"); shift 2 ;;
        --status) status_only=true; shift ;;
        --progress) progress_only=true; shift ;;
        --regenerate) regenerate=true; shift ;;
        --foreground) foreground=true; foreground_requested=true; shift ;;
        --runtime-only) runtime_only=true; shift ;;
        --prompt-credentials) credentials=(--prompt-credentials); shift ;;
        --walltime|--coordinator-walltime|--backend|--workers|--mantle-alpha|--grace-solution|--mode|--pipeline|--grace-stage|--data-root|--end-date)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || {
                echo "$1 requires a value." >&2; exit 2;
            }
            if [[ ( $1 == --grace-solution || $1 == --mode ) && $stage != reference ]]; then
                echo "$1 applies only to the reference stage." >&2; exit 2
            fi
            if [[ ( $1 == --pipeline || $1 == --end-date ) && $stage != grace ]]; then
                echo "$1 applies only to the grace stage." >&2; exit 2
            fi
            if [[ $1 == --mantle-alpha && $stage != reference && $stage != figures ]]; then
                echo "$1 applies only to reference/figures." >&2; exit 2
            fi
            case "$1" in
                --walltime) walltime_override=$2 ;;
                --coordinator-walltime) coordinator_walltime_override=$2 ;;
                --backend) backend=$2 ;;
                --workers) workers=$2 ;;
                --grace-solution) solution=$2 ;;
                --mode) mode=$2 ;;
                --mantle-alpha) mantle_alpha=$2 ;;
                --pipeline) pipeline=$2 ;;
                --grace-stage) grace_stage=$2 ;;
                --data-root) export GRACE_PIPELINE_DATA_ROOT=$2; explicit_data=true ;;
                --end-date) end_date=$2 ;;
            esac
            shift 2
            ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
if [[ $regenerate == true && $stage != intermediate && $stage != full && $stage != coarse ]]; then
    echo '--regenerate applies only to coarse/intermediate/full.' >&2; exit 2
fi
if [[ ${#credentials[@]} -gt 0 && ( $stage != grace || $pipeline == mssa || $explicit_data == true ) ]]; then
    echo '--prompt-credentials requires a grace download stage.' >&2; exit 2
fi
[[ $mantle_alpha == 0.13 ]] || {
    echo 'Invalid mantle alpha.' >&2; exit 2;
}
[[ $backend == parallel || $backend == slurm ]] || { echo 'Invalid backend.' >&2; exit 2; }
[[ $workers =~ ^[1-9][0-9]*$ ]] || { echo 'Workers must be positive.' >&2; exit 2; }
[[ $solution =~ ^(CSR|GFZ|JPL|ITSG|MSSA|UNIFORM)$ ]] || { echo 'Invalid GRACE solution.' >&2; exit 2; }
[[ $mode == trend || ( $mode == monthly && $solution == MSSA ) ]] || {
    echo 'Monthly mode requires MSSA.' >&2; exit 2;
}
[[ $pipeline =~ ^(ddk5|mssa|both)$ && $grace_stage =~ ^(ddk5|both)$ ]] || {
    echo 'Invalid GRACE stage or pipeline.' >&2; exit 2;
}
mantle_key=${mantle_alpha/./p}
python="$PWD/workspace_venv/bin/python"
export PYTHONUNBUFFERED=1
config="$PWD/workflow_inputs/local/pipeline-configs/$RUN_NAME-$stage"
if [[ $status_only == true ]]; then
    if [[ $stage != coarse && $stage != intermediate && $stage != full || $regenerate == true ]]; then
        echo '--status requires coarse/intermediate/full without --regenerate.' >&2; exit 2
    fi
    status_options=()
    [[ $progress_only == false ]] || status_options+=(--progress)
    exec "$python" python_scripts/load_models_pipeline.py status --config "$config/pipeline.json" "${status_options[@]}"
fi
if [[ $progress_only == true ]]; then
    echo '--progress requires --status.' >&2; exit 2
fi
[[ -z $walltime_override ]] || SLURM_WALLTIME=$walltime_override
[[ -z $coordinator_walltime_override ]] || SLURM_COORDINATOR_WALLTIME=$coordinator_walltime_override
pinned=false
if [[ ( $stage == coarse || $stage == intermediate || $stage == full ) &&
      $regenerate == false && -f "$config/pipeline.json" ]]; then
    pinned=true
fi
if [[ $pinned == true && $explicit_data == false ]]; then
    unset GRACE_PIPELINE_DATA_ROOT
fi
if [[ -z ${GRACE_PIPELINE_DATA_ROOT:-} && $stage != grace && $pinned == false ]]; then
    GRACE_PIPELINE_DATA_ROOT=$("$python" -c '
from pathlib import Path
from pyGFOToolbox.config import mission_dir
from python_scripts.grace_product_layout import default_data_root
print(default_data_root(Path(mission_dir)).resolve())
')
    export GRACE_PIPELINE_DATA_ROOT
fi
mkdir -p .cache/pipeline-logs
export MPLCONFIGDIR=${MPLCONFIGDIR:-$PWD/.cache/matplotlib}
mkdir -p "$MPLCONFIGDIR"
if [[ -n ${GRACE_PIPELINE_DATA_ROOT:-} ]]; then
    GRACE_PIPELINE_DATA_ROOT=$(cd -- "$GRACE_PIPELINE_DATA_ROOT" && pwd)
    export GRACE_PIPELINE_DATA_ROOT
fi
controls=(--backend "$backend" --workers "$workers")
if [[ $backend == slurm ]]; then
    controls=(--backend slurm --account "${SLURM_ACCOUNT:-grgs}"
        --max-running "${SLURM_MAX_RUNNING:-600}" --walltime "${SLURM_WALLTIME:-08:00:00}"
        --memory "${SLURM_MEMORY:-8G}" --cpus-per-task 1)
    [[ -z ${SLURM_PARTITION:-} ]] || controls+=(--partition "$SLURM_PARTITION")
    [[ -z ${SLURM_PYTHON_MODULE:-} ]] || controls+=(--python-module "$SLURM_PYTHON_MODULE")
fi
if [[ $runtime_only == true ]]; then
    export WORKSPACE_VALIDATION_RUNTIME_ONLY=1
fi
if [[ $backend == slurm && ( $stage == intermediate || $stage == full ) && $foreground_requested == false ]]; then
    log="$PWD/.cache/pipeline-logs/$RUN_NAME-$stage-%j.log"
    options=(--backend slurm --workers "$workers" --grace-stage "$grace_stage" --foreground)
    [[ -z $walltime_override ]] || options+=(--walltime "$walltime_override")
    [[ -z $coordinator_walltime_override ]] || options+=(--coordinator-walltime "$coordinator_walltime_override")
    options+=("${reuse_intermediate[@]}")
    [[ $regenerate != true ]] || options+=(--regenerate)
    [[ $runtime_only != true ]] || options+=(--runtime-only)
    [[ -z ${GRACE_PIPELINE_DATA_ROOT:-} ]] || options+=(--data-root "$GRACE_PIPELINE_DATA_ROOT")
    printf -v command '%q ' bash "$PWD/python_scripts/run_load_workflow.sh" "$stage" "${options[@]}"
    scheduler=(sbatch --job-name "$RUN_NAME-$stage-coordinator" --chdir "$PWD"
        --account "${SLURM_ACCOUNT:-grgs}" --cpus-per-task 1
        --time "${SLURM_COORDINATOR_WALLTIME:-24:00:00}"
        --mem "${SLURM_COORDINATOR_MEMORY:-20G}" --output "$log" --error "$log")
    [[ -z ${SLURM_PARTITION:-} ]] || scheduler+=(--partition "$SLURM_PARTITION")
    {
        printf '#!/bin/bash\nset -euo pipefail\n'
        [[ -z ${SLURM_PYTHON_MODULE:-} ]] || printf 'module load %q\n' "$SLURM_PYTHON_MODULE"
        printf 'exec %s\n' "$command"
    } | "${scheduler[@]}"
    echo "Coordinator log: $log"
    exit 0
fi
if [[ $foreground == false ]]; then
    log=".cache/pipeline-logs/$RUN_NAME-$stage-$(date -u +%Y%m%dT%H%M%S%NZ).log"
    options=(--backend "$backend" --workers "$workers" --grace-stage "$grace_stage" --foreground)
    [[ -z $walltime_override ]] || options+=(--walltime "$walltime_override")
    [[ -z $coordinator_walltime_override ]] || options+=(--coordinator-walltime "$coordinator_walltime_override")
    options+=("${reuse_intermediate[@]}")
    [[ $regenerate != true ]] || options+=(--regenerate)
    [[ $runtime_only != true ]] || options+=(--runtime-only)
    [[ -z ${GRACE_PIPELINE_DATA_ROOT:-} ]] || options+=(--data-root "$GRACE_PIPELINE_DATA_ROOT")
    nohup bash python_scripts/run_load_workflow.sh "$stage" "${options[@]}" > "$log" 2>&1 < /dev/null &
    echo "Coordinator PID: $!; log: $log"
    exit 0
fi
case "$stage" in
    grace)
        data_options=()
        if [[ $pipeline != mssa && $explicit_data == false ]]; then
            snapshot=$("$python" -c 'from pathlib import Path; from uuid import uuid4; from pyGFOToolbox.config import mission_dir; print(Path(mission_dir) / "monthly_downloads" / uuid4().hex)')
            "$python" -m pyGFOToolbox.download_inputs --end-date "$end_date" \
                --workers "$workers" --output "$snapshot" "${credentials[@]}"
            data_options=(--data-root "$snapshot/Data")
        elif [[ -n ${GRACE_PIPELINE_DATA_ROOT:-} ]]; then
            data_options=(--data-root "$GRACE_PIPELINE_DATA_ROOT")
        fi
        "$python" python_scripts/grace_pipeline.py --pipeline "$pipeline" --interval 1 \
            --workers "$workers" --end-date "$end_date" "${data_options[@]}"
        ;;
    check)
        flags=(--scientific --grace-stage "$grace_stage")
        [[ $runtime_only != true ]] || flags+=(--runtime-only)
        bash scripts/check.sh "${flags[@]}"
        ;;
    coarse|intermediate|full|reference)
        if [[ $pinned == true ]]; then
            echo "Resuming pinned pipeline: $config/pipeline.json"
            exports=(--ocean-mean-trends-only)
            [[ $stage != coarse ]] || exports=(--verify-reduced)
            "$python" python_scripts/load_models_pipeline.py run \
                --config "$config/pipeline.json" --resume "${exports[@]}" "${reuse_intermediate[@]}" -- "${controls[@]}" \
                --harmonic-width 256 --frequency-width 512 --time-width 64
            exit 0
        fi
        scope=full
        [[ $stage != coarse ]] || scope=test
        [[ $stage != intermediate ]] || scope=intermediate
        [[ $stage != full ]] || grace_stage=both
        [[ $stage != intermediate ]] || grace_stage=ddk5
        [[ $stage != reference || $solution != MSSA ]] || grace_stage=both
        template=${LOAD_TEMPLATE:-}
        [[ $stage != intermediate ]] || template=
        if [[ -z "$template" ]]; then
            inputs=$("$python" -c 'from symbolic_base_models import output_directory; import sys; print(output_directory("load_models") / "workflow_inputs" / sys.argv[1])' "$scope-$grace_stage")
            selection=()
            [[ $stage != reference ]] || selection=(--grace-solution "$solution")
            "$python" python_scripts/load_models_pipeline.py prepare-inputs \
                --scope "$scope" --grace-stage "$grace_stage" --output-root "$inputs" \
                "${selection[@]}"
            template="$inputs/load-template.json"
        fi
        if [[ $stage == reference ]]; then
            "$python" python_scripts/reference_model.py --load-template "$template" \
                --name "$RUN_NAME-reference-mantle-$mantle_key" --mantle-alpha "$mantle_alpha" \
                --grace-solution "$solution" --mode "$mode" \
                --include-elastic --execute -- "${controls[@]}" \
                --harmonic-width 256 --frequency-width 512 --time-width 64
        else
            config="$PWD/workflow_inputs/local/pipeline-configs/$RUN_NAME-$stage"
            "$python" python_scripts/load_models_pipeline.py design \
                --scope "$scope" --name "$RUN_NAME-$scope" \
                --load-template "$template" --config-dir "$config"
            exports=()
            if [[ $stage == coarse ]]; then
                exports+=(--verify-reduced)
            else
                exports+=(--ocean-mean-trends-only)
            fi
            [[ $regenerate == true ]] || exports+=(--resume)
            "$python" python_scripts/load_models_pipeline.py run \
                --config "$config/pipeline.json" "${exports[@]}" "${reuse_intermediate[@]}" -- "${controls[@]}" \
                --harmonic-width 256 --frequency-width 512 --time-width 64
        fi
        ;;
    figures)
        echo "Use run_rheology_figures.sh --collection public with your collection config." >&2
        exit 2
        ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
