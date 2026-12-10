#!/usr/bin/env bash
# Install the pinned standalone interpreter without changing system Python.
set -euo pipefail
workspace_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
version=$(< "$workspace_dir/requirements/python-version.txt")
[[ "$version" == 3.12.1 ]] || { echo 'Unsupported Python runtime pin.' >&2; exit 1; }
prefix="$workspace_dir/.cache/python/$version"
if [[ -x "$prefix/bin/python3.12" ]]; then
    "$prefix/bin/python3.12" -c 'import ssl, sqlite3, bz2, lzma, ctypes, sys; assert sys.version_info[:3] == (3, 12, 1)'
    exit 0
fi
[[ $(uname -s) == Linux ]] || { echo 'Supply WORKSPACE_PYTHON on non-Linux systems.' >&2; exit 1; }
platform="$(uname -m)-unknown-linux-gnu"
checksum=$(awk -v platform="$platform" '$1 == platform {print $2}' \
    "$workspace_dir/requirements/python-standalone.tsv")
[[ -n "$checksum" ]] || { echo "Unsupported managed platform: $platform" >&2; exit 1; }
filename="cpython-$version+20240107-$platform-install_only.tar.gz"
archive="$workspace_dir/.cache/python/$filename"
mkdir -p "$(dirname "$archive")"
if [[ ! -f "$archive" ]]; then
    curl --fail --location --retry 2 --output "$archive.partial" \
        "https://github.com/astral-sh/python-build-standalone/releases/download/20240107/$filename"
    mv "$archive.partial" "$archive"
fi
printf '%s  %s\n' "$checksum" "$archive" | sha256sum --check
staging=$(mktemp -d "$workspace_dir/.cache/python/install-XXXXXX")
trap 'rm -rf -- "$staging"' EXIT
tar -xzf "$archive" -C "$staging"
"$staging/python/bin/python3.12" -c 'import ssl, sqlite3, bz2, lzma, ctypes, sys; assert sys.version_info[:3] == (3, 12, 1)'
mv "$staging/python" "$prefix"
