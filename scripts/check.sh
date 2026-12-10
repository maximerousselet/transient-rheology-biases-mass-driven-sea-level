#!/usr/bin/env bash
# Run dependency-ordered library tests; scientific tests require an explicit option.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
python="$root/workspace_venv/bin/python"
export MPLBACKEND=Agg
export WORKSPACE_VALIDATION_RUNTIME_ONLY=1
options=()
libraries=()
list_only=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --runtime-only) shift ;;
        --scientific|--figures|--slurm) options+=("$1"); shift ;;
        --list-tests) options+=(--list); list_only=true; shift ;;
        --grace-stage)
            [[ $# -ge 2 && ( $2 == ddk5 || $2 == both ) ]] || exit 2
            export WORKSPACE_GRACE_STAGE="$2"; shift 2 ;;
        --help|-h)
            echo 'Usage: check.sh [--runtime-only] [--scientific [--slurm] | --figures]'
            echo '                [--grace-stage ddk5|both] [--list-tests] [library ...]'
            exit 0 ;;
        --*) echo "Unknown option: $1" >&2; exit 2 ;;
        *)
            [[ $1 != */* && -f "$root/$1/pyproject.toml" ]] || exit 2
            libraries+=("$root/$1"); shift ;;
    esac
done
if [[ ${#libraries[@]} -eq 0 ]]; then
    libraries=("$root/symbolic_base_models" "$root/alna" "$root/pygfotoolbox" \
        "$root/load_models" "$root/scientific_figures")
fi
if [[ $list_only == false ]]; then
    "$python" -m pip check
fi
source scripts/temporary_environment.sh
"$python" scripts/library_tests.py "${options[@]}" "${libraries[@]}"
if [[ $list_only == false ]]; then
    "$python" -m pytest scripts/tests_postseismic_workflow.py scripts/tests_rheology_comparison.py \
        scripts/tests_grace_product_hashes.py scripts/tests_grace_product_layout.py \
        scripts/tests_patch_pymssa.py -q
fi
