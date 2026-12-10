#!/usr/bin/env bash
# Protect retained monthly solutions; never delete or relocate their contents.
set -euo pipefail
workspace_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
mode=${1:---check}
if [[ $# -gt 1 || ( "$mode" != --check && "$mode" != --apply ) ]]; then
    echo 'Usage: protect_monthly_solutions.sh [--check|--apply]' >&2
    exit 2
fi
IFS= read -r data_parent < "$workspace_dir/data_path.txt"
mission="$data_parent/common_data/data/scripts/pygfotoolbox/GRACE(-FO)"
[[ -d "$mission" ]] || { echo "Missing mission storage: $mission" >&2; exit 1; }
roots=()
for product in GSM GAA GAB GAC GAD; do
    if [[ -d "$mission/Data/$product" ]]; then
        roots+=("$mission/Data/$product")
    fi
done
for snapshot in "$mission"/monthly_downloads/*; do
    if [[ -f "$snapshot/SUCCESS" && -d "$snapshot/Data/GSM" ]]; then
        roots+=("$snapshot")
    fi
done
[[ ${#roots[@]} -gt 0 ]] || { echo 'No monthly-solution source directories found.' >&2; exit 1; }
for candidate in "$mission"/GRACE\(-FO\)_DDK* "$mission"/pipeline_validation/*; do
    [[ -d "$candidate" ]] || continue
    if [[ "$candidate" == */GRACE\(-FO\)_DDK* ]] || \
        compgen -G "$candidate/*_DDK5.nc" > /dev/null || \
        [[ -f "$candidate/ENSEMBLE_MSSA.nc" ]]; then
        roots+=("$candidate")
    fi
done
for root in "${roots[@]}"; do
    [[ -d "$root" && ! -L "$root" ]] || {
        echo "Invalid monthly-solution storage: $root" >&2
        exit 1
    }
    echo "Monthly-solution storage: $root"
done
if [[ "$mode" == --apply ]]; then
    if [[ "$EUID" != 0 ]]; then
        echo "Run with sudo: sudo bash $workspace_dir/scripts/protect_monthly_solutions.sh --apply" >&2
        exit 1
    fi
fi
"$workspace_dir/workspace_venv/bin/python" - "$mode" "${roots[@]}" <<'PY'
from pathlib import Path
import subprocess
import sys

def find_unprotected(paths: list[Path]) -> list[str]:
    """
    Checks exact paths without reapplying attributes to already immutable directories.
    """

    unprotected = []

    for start in range(0, len(paths), 200):

        group = paths[start:start + 200]
        result = subprocess.run(
            ["lsattr", "-d", "--", *(str(path) for path in group)],
            check=True, capture_output=True, text=True,
        )

        for line in result.stdout.splitlines():

            flags, name = line.split(maxsplit=1)

            if "i" not in flags:

                unprotected.append(name)

    return unprotected


paths = []
for argument in sys.argv[2:]:
    root = Path(argument)
    paths.extend([root, *root.rglob("*")])
if any(path.is_symlink() for path in paths):
    raise SystemExit("Monthly storage contains symlinks; review before claiming protection.")

unprotected = find_unprotected(paths)
if sys.argv[1] == "--apply" and unprotected:
    # Protect children before their parents; never unset an existing immutable flag.
    unprotected.sort(key=lambda name: len(Path(name).parts), reverse=True)
    for start in range(0, len(unprotected), 200):
        subprocess.run(["chattr", "+i", "--", *unprotected[start:start + 200]], check=True)
    unprotected = find_unprotected(paths)

if unprotected:
    print(f"UNPROTECTED: {len(unprotected)} paths; first examples:", file=sys.stderr)
    print("\n".join(unprotected[:10]), file=sys.stderr)
    raise SystemExit(1)
print(f"Verified immutable deletion protection on {len(paths)} paths.")
PY
