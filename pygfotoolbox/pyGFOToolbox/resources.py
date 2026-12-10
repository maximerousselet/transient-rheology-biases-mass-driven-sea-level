"""
Verifies external scientific resources against immutable upstream checksums.
"""

import hashlib
import os
import shutil
import subprocess
import tarfile
import tempfile
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from .config import mission_dir, source_input_dir

__all__ = [
    "Resource",
    "read_resources",
    "verify_resources",
    "verify_workspace_inputs",
    "fetch_resource",
    "matches_resource",
    "main",
    "read_archive",
    "fetch_archive",
    "install_archive",
]


@dataclass(frozen=True)
class Resource:
    """
    Describes an exact upstream file stored relative to the configured mission root.
    """

    sha256: str
    size: int
    path: Path
    url: str


def read_resources() -> list[Resource]:
    """
    Reads pinned checksums and rejects paths outside mission storage.
    """

    resources = []
    manifest = Path(__file__).with_name("resources.tsv")

    for line in manifest.read_text(encoding="utf-8").splitlines():

        checksum, size, relative, url = line.split("\t")
        path = Path(relative)

        if path.is_absolute() or ".." in path.parts:

            raise ValueError(f"Invalid scientific resource path: {relative}.")

        resources.append(Resource(checksum, int(size), path, url))

    return resources


def matches_resource(path: Path, resource: Resource) -> bool:
    """
    Checks both size and content without loading a complete kernel into memory.
    """

    if not path.is_file() or path.stat().st_size != resource.size:

        return False

    with path.open("rb") as stream:

        return hashlib.file_digest(stream, "sha256").hexdigest() == resource.sha256


def fetch_resource(resource: Resource, root: Path) -> None:
    """
    Downloads verified bytes atomically without replacing existing resource files.
    """

    target = root / resource.path

    if not target.resolve().is_relative_to(root.resolve()):

        raise ValueError(f"Scientific resource escapes mission storage: {target}.")

    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=target.parent, suffix=".download")
    temporary_path = Path(temporary)

    try:

        with os.fdopen(descriptor, "wb") as stream, urlopen(resource.url, timeout=60) as response:

            shutil.copyfileobj(response, stream)

        if not matches_resource(temporary_path, resource):

            raise ValueError(f"Scientific resource checksum mismatch: {resource.path}.")

        os.link(temporary_path, target)

    finally:

        temporary_path.unlink(missing_ok=True)


def verify_resources(root: Path, fetch: bool = False) -> None:
    """
    Requires every pinned resource, optionally fetching missing files from upstream.
    """

    for resource in read_resources():

        target = root / resource.path

        if not target.exists() and fetch:

            fetch_resource(resource, root)

        if not matches_resource(target, resource):

            raise FileNotFoundError(
                f"Missing or changed scientific resource: {target}. Restore the exact file from "
                "the mission resource backup, or use --fetch with upstream access."
            )


def verify_workspace_inputs() -> None:
    """
    Verifies archived kernels/fixtures and versioned ancillary correction inputs in source.
    """

    root = Path(source_input_dir)
    verify_resources(root)
    manifest = Path(__file__).with_name("source_resources.tsv")

    for line in manifest.read_text(encoding="utf-8").splitlines():

        checksum, size, relative = line.split("\t")
        path = Path(relative)

        if path.is_absolute() or ".." in path.parts:

            raise ValueError(f"Invalid workspace correction path: {relative}.")

        resource = Resource(checksum, int(size), path, "")

        if not matches_resource(root / path, resource):

            raise FileNotFoundError(f"Missing or changed workspace correction input: {relative}.")


def read_archive() -> Resource:
    """
    Reads the exact external release archive needed by a fresh checkout.
    """

    line = Path(__file__).with_name("resource_archive.tsv").read_text(encoding="utf-8").strip()
    checksum, size, path, url = line.split("\t")
    return Resource(checksum, int(size), Path(path), url)


def fetch_archive(root: Path) -> Path:
    """
    Uses authenticated GitHub access only when the pinned local archive is absent.
    """

    resource = read_archive()
    target = root / resource.path

    if matches_resource(target, resource):

        return target

    if target.exists():

        raise ValueError(f"Scientific archive checksum mismatch: {target}.")

    if shutil.which("gh") is None:

        raise RuntimeError(
            "Private scientific-input downloads require authenticated GitHub CLI access. "
            "Alternatively restore the pinned archive from your mission backup and use --archive."
        )

    target.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=target.parent) as staging:

        subprocess.run(
            [
                "gh",
                "release",
                "download",
                "scientific-inputs-v1",
                "--repo",
                "maximerousselet/pygfotoolbox",
                "--pattern",
                target.name,
                "--dir",
                staging,
            ],
            check=True,
        )
        downloaded = Path(staging) / target.name

        if not matches_resource(downloaded, resource):

            raise ValueError("Downloaded scientific archive failed checksum verification.")

        os.link(downloaded, target)

    return target


def install_archive(archive_path: Path, root: Path) -> None:
    """
    Restores verified regular files without extracting other archive members or overwriting files.
    """

    if not matches_resource(archive_path, read_archive()):

        raise ValueError(f"Scientific archive checksum mismatch: {archive_path}.")

    with tarfile.open(archive_path, "r:gz") as archive:

        for resource in read_resources():

            target = root / resource.path

            if target.exists():

                if not matches_resource(target, resource):

                    raise ValueError(f"Existing scientific resource checksum mismatch: {target}.")

                continue

            member = archive.getmember(resource.path.as_posix())

            if not member.isfile():

                raise ValueError(
                    f"Scientific archive member must be a regular file: {member.name}."
                )

            if not target.resolve().is_relative_to(root.resolve()):

                raise ValueError(f"Scientific resource escapes mission storage: {target}.")

            stream = archive.extractfile(member)

            if stream is None:

                raise ValueError(f"Scientific archive member cannot be read: {member.name}.")

            target.parent.mkdir(parents=True, exist_ok=True)

            with stream:

                descriptor, temporary = tempfile.mkstemp(dir=target.parent, suffix=".input")
                temporary_path = Path(temporary)

                try:

                    with os.fdopen(descriptor, "wb") as output:

                        shutil.copyfileobj(stream, output)

                    if not matches_resource(temporary_path, resource):

                        raise ValueError(f"Scientific resource checksum mismatch: {resource.path}.")

                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.link(temporary_path, target)

                finally:

                    temporary_path.unlink(missing_ok=True)


def main() -> None:
    """
    Verifies installed mission inputs or restores their exact external release archive.
    """

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing scientific inputs.")
    parser.add_argument(
        "--archive", type=Path, help="Restore inputs from the pinned local archive."
    )
    args = parser.parse_args()
    root = Path(source_input_dir)

    try:

        if args.archive:

            install_archive(args.archive, root)

        elif args.fetch and not all(matches_resource(root / r.path, r) for r in read_resources()):

            install_archive(fetch_archive(Path(mission_dir)), root)

        verify_workspace_inputs()

    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, URLError) as error:

        parser.exit(1, f"Scientific resource setup failed: {error}\n")

    print(f"All {len(read_resources())} pinned GRACE scientific resources verified.")


if __name__ == "__main__":

    main()
