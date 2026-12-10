"""
Downloads the public Frederikse spreadsheet and ensemble with pinned SHA-256 verification.
"""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

DATA = Path(__file__).resolve().parents[1] / "load_models/load_models/data"
BASE_URL = "https://zenodo.org/records/3862995/files/"
DOWNLOADS = ("global_basin_timeseries.xlsx", "GMSL_ensembles.nc")


def download_file(destination: Path, checksum: str, url: str) -> None:
    """
    Preserves existing inputs and installs a download only after verifying its checksum.
    """

    if destination.exists():

        if hashlib.sha256(destination.read_bytes()).hexdigest() != checksum:

            raise ValueError(f"Conflicting scientific input: {destination}.")

        print(f"Verified {destination.name}.")
        return

    with urlopen(url, timeout=120) as response:

        payload = response.read()

    if hashlib.sha256(payload).hexdigest() != checksum:

        raise ValueError(f"Downloaded input checksum mismatch: {destination.name}.")

    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("xb") as output:

        output.write(payload)

    print(f"Downloaded and verified {destination.name}.")


def download_inputs(directory: Path) -> None:
    """
    Resolves checksums from the source inventory and reports unpublished conversion inputs.
    """

    manifest: object = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))

    if not isinstance(manifest, list):

        raise ValueError("Scientific input manifest must be a list.")

    checksums: dict[str, str] = {}

    for row in manifest:

        if not isinstance(row, dict) or not isinstance(row.get("file"), str):

            raise ValueError("Scientific input records must name their files.")

        checksum = row.get("sha256")

        if not isinstance(checksum, str) or len(checksum) != 64:

            raise ValueError("Scientific input records must contain SHA-256 hashes.")

        checksums[row["file"]] = checksum

    for name in DOWNLOADS:

        download_file(directory / name, checksums[name], BASE_URL + name + "?download=1")

    missing = [
        name
        for name in ("global_basin_timeseries.csv", "README")
        if not (directory / name).is_file()
    ]

    if missing:

        raise ValueError(
            "Public downloads verified, but exact local conversion/attribution inputs are missing: "
            + ", ".join(missing)
            + ". See docs/REPRODUCIBILITY.md; no replacement bytes were invented."
        )

    for name in ("global_basin_timeseries.csv", "README"):

        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != checksums[name]:

            raise ValueError(f"Scientific input checksum mismatch: {name}.")


def main() -> None:
    """
    Downloads to the owning source-input directory or an explicit validation directory.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DATA)
    options = parser.parse_args()

    try:

        download_inputs(options.directory)

    except (OSError, ValueError) as error:

        parser.exit(1, f"Input acquisition failed: {error}\n")


if __name__ == "__main__":

    main()
