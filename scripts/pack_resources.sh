#!/usr/bin/env bash
# Reuses the exact compressed scientific-input archive pinned by the owning library.
set -euo pipefail

workspace_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
manifest="$workspace_dir/pygfotoolbox/pyGFOToolbox/resource_archive.tsv"
IFS=$'\t' read -r checksum size relative_path release_url < "$manifest"
bundle="$workspace_dir/scientific_inputs/${relative_path##*/}"

verify_archive() {
    [[ -f "$1" && "$(wc -c < "$1")" -eq "$size" ]] &&
        [[ "$(sha256sum -- "$1" | cut -d ' ' -f1)" == "$checksum" ]]
}

verify_parts() {
    [[ -f "$bundle.part00" && -f "$bundle.part01" ]] &&
        [[ "$(cat -- "$bundle.part00" "$bundle.part01" | wc -c)" -eq "$size" ]] &&
        [[ "$(cat -- "$bundle.part00" "$bundle.part01" | sha256sum | cut -d ' ' -f1)" == "$checksum" ]]
}

if [[ "${1:-}" == --assemble ]]; then
    [[ $# -eq 2 ]] || { echo 'Usage: pack_resources.sh --assemble DESTINATION' >&2; exit 2; }
    verify_parts || { echo 'Missing or changed scientific archive parts.' >&2; exit 1; }
    destination="$2"
    if verify_archive "$destination"; then
        exit 0
    fi
    [[ ! -e "$destination" ]] || { echo "Conflicting archive: $destination" >&2; exit 1; }
    mkdir -p -- "${destination%/*}"
    temporary="$(mktemp "${destination}.XXXXXX")"
    trap 'rm -f -- "$temporary"' EXIT
    cat -- "$bundle.part00" "$bundle.part01" > "$temporary"
    verify_archive "$temporary"
    ln -- "$temporary" "$destination"
    exit 0
fi
[[ $# -eq 0 ]] || { echo 'Unknown resource packaging option.' >&2; exit 2; }

if verify_parts; then
    printf 'Pinned scientific-input parts are ready: %s.part00 and .part01\n' "$bundle"
    exit 0
fi

[[ ! -e "$bundle.part00" && ! -e "$bundle.part01" ]] || {
    echo "Missing or conflicting repository archive parts: $bundle; refusing to overwrite." >&2
    exit 1
}

IFS= read -r data_parent < "$workspace_dir/data_path.txt"
[[ "$data_parent" == /* ]] || { echo 'Expected an absolute data parent.' >&2; exit 1; }
mission="$data_parent/common_data/data/scripts/pygfotoolbox/GRACE(-FO)"
if [[ ! -d "$mission" && -d "$data_parent/common_data/GRACE(-FO)" ]]; then
    mission="$data_parent/common_data/GRACE(-FO)"
fi
source_archive="$mission/$relative_path"
verify_archive "$source_archive" || {
    echo "Missing or changed pinned archive: $source_archive" >&2
    exit 1
}

mkdir -p -- "${bundle%/*}"
staging="$(mktemp -d "${bundle}.XXXXXX")"
trap 'rm -rf -- "$staging"' EXIT
half_size="$(( (size + 1) / 2 ))"
[[ "$half_size" -lt 50000000 ]] || { echo 'Archive requires more than two parts.' >&2; exit 1; }
head -c "$half_size" -- "$source_archive" > "$staging/part00"
tail -c "+$((half_size + 1))" -- "$source_archive" > "$staging/part01"
[[ "$(cat "$staging/part00" "$staging/part01" | sha256sum | cut -d ' ' -f1)" == "$checksum" ]]
ln -- "$staging/part00" "$bundle.part00"
ln -- "$staging/part01" "$bundle.part01"
printf 'Prepared two scientific-input archive parts for Git: %s\n' "$bundle"
