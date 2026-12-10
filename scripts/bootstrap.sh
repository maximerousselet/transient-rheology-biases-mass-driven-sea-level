#!/usr/bin/env bash
# Provision the pinned numerical environment and editable paper libraries.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
python="${WORKSPACE_PYTHON:-$root/.cache/python/3.12.1/bin/python3.12}"
configuration=()
with_gmt=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --runtime-only) shift ;;
        --gmt) with_gmt=true; shift ;;
        --data-parent)
            [[ $# -ge 2 ]] || { echo '--data-parent requires a directory.' >&2; exit 2; }
            configuration+=("$1" "$2"); shift 2 ;;
        *) echo 'Usage: bootstrap.sh [--data-parent DIRECTORY] [--runtime-only] [--gmt]' >&2; exit 2 ;;
    esac
done
cd "$root"
if [[ ! -x workspace_venv/bin/python ]]; then
    if [[ -z ${WORKSPACE_PYTHON:-} ]]; then
        bash scripts/install_python.sh
    fi
    "$python" -c 'import sys; assert sys.version_info[:3] == (3, 12, 1)'
    "$python" -m venv workspace_venv
fi
python="$root/workspace_venv/bin/python"
"$python" -c 'import sys; assert sys.version_info[:3] == (3, 12, 1)'
certificate_file="$("$python" scripts/certificate_runtime.py --install-startup)"
if [[ -z ${SSL_CERT_FILE+x} && -n $certificate_file ]]; then
    export SSL_CERT_FILE="$certificate_file"
fi
"$python" scripts/numerical_runtime.py --install-startup
"$python" symbolic_base_models/symbolic_base_models/configuration.py "${configuration[@]}"
"$python" scripts/temporary_runtime.py --install-startup
source scripts/temporary_environment.sh
"$python" -m pip install --upgrade -c requirements/constraints.txt pip setuptools wheel
"$python" -m pip install --no-build-isolation -r requirements/runtime.txt
"$python" scripts/patch_pymssa.py
if [[ $with_gmt == true ]]; then
    "$python" pygfotoolbox/pyGFOToolbox/gmt_support.py --native
    "$python" -m pip install -c requirements/constraints.txt -e './pygfotoolbox[gmt]'
    "$python" pygfotoolbox/pyGFOToolbox/gmt_support.py
fi
if [[ -f scientific_inputs/grace-scientific-inputs-v1.tar.gz.part00 ]]; then
    archive="$root/.cache/scientific_inputs/grace-scientific-inputs-v1.tar.gz"
    bash scripts/pack_resources.sh --assemble "$archive"
    "$python" -m pyGFOToolbox.resources --archive "$archive"
else
    echo 'GRACE resource bundle is not distributed. Obtain the pinned inputs before tests (README.md).'
fi
"$python" -m pip check
