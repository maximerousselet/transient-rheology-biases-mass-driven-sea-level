#!/usr/bin/env bash
# Source this file to configure temporary storage for a workspace shell or batch job.
workspace_temporary_settings="$("$(dirname -- "${BASH_SOURCE[0]}")/../workspace_venv/bin/python" \
    "$(dirname -- "${BASH_SOURCE[0]}")/temporary_runtime.py")" || return
while IFS= read -r workspace_temporary_setting; do
    export "$workspace_temporary_setting"
done <<< "$workspace_temporary_settings"
unset workspace_temporary_settings workspace_temporary_setting
