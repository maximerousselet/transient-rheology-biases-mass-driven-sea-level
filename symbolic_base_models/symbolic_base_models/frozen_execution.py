"""
Prepares deterministic code bundles and the shared local/array worker command.
"""

import hashlib
import io
import os
import sys
import zipfile
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path

from . import frozen_runtime
from .execution import (
    ExecutionContext,
    ExecutionRequest,
    Submission,
    numerical_thread_environment,
    render_array,
    resources_for,
    submit_array,
)
from .indexed_records import canonical, durable_write, read_bounded
from .local_execution import run_commands

__all__ = ["freeze_sources", "worker_command", "dispatch_workers"]
BUNDLE_LIMIT = 64 * 1024 * 1024
BOOTSTRAP = """import hashlib,io,os,stat,sys,types,zipfile
from pathlib import Path
p=Path(sys.argv[1])
fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
with os.fdopen(fd,'rb') as f:
    if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
        raise ValueError('Immutable runtime must be a regular file.')
    b=f.read(64*1024*1024+1)
if len(b)>64*1024*1024 or hashlib.sha256(b).hexdigest()!=sys.argv[2]:
    raise ValueError('Immutable runtime checksum does not match.')
z=zipfile.ZipFile(io.BytesIO(b))
m=types.ModuleType('symbolic_base_models.frozen_runtime')
m.__file__='<verified-bootstrap>'
sys.modules[m.__name__]=m
exec(compile(z.read('bootstrap.py'),m.__file__,'exec'),m.__dict__)
m.launch(b,sys.argv[2],sys.argv[3],int(sys.argv[4]))
"""


def freeze_sources(
    directory: Path,
    repositories: Mapping[str, Path],
    packages: Mapping[str, Path],
    distributions: tuple[str, ...],
) -> Path:
    """
    Captures owned Python bytes and installed versions; publication never replaces a bundle.
    """

    files = collect_sources(repositories)
    modules = module_names(files, packages)
    members = {f"sources/{index:08d}.py": value for index, value in enumerate(files.values())}
    references = dict(zip(files, members))
    members["manifest.json"] = canonical(
        {
            "schema": "frozen-python/v1",
            "files": references,
            "modules": modules,
            "versions": distribution_versions(distributions),
        }
    )
    members["bootstrap.py"] = Path(frozen_runtime.__file__).read_bytes()
    stream = io.BytesIO()

    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:

        for name, value in sorted(members.items()):

            entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.external_attr = 0o100444 << 16
            archive.writestr(entry, value)

    payload = stream.getvalue()

    if len(payload) > BUNDLE_LIMIT:

        raise ValueError("Immutable source bundle exceeds its byte limit.")

    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"runtime-{hashlib.sha256(payload).hexdigest()}.zip"

    if destination.exists():

        if read_bounded(destination, BUNDLE_LIMIT) != payload:

            raise ValueError("Existing immutable source bundle is damaged.")

    else:

        try:

            durable_write(destination, payload)

        except FileExistsError:

            if read_bounded(destination, BUNDLE_LIMIT) != payload:

                raise ValueError("Concurrent immutable source publication differs.") from None

    return destination


def collect_sources(repositories: Mapping[str, Path]) -> dict[str, bytes]:
    """
    Captures owned source inventories without following symbolic links.
    """

    files: dict[str, bytes] = {}

    for root in repositories.values():

        for path in sorted(root.absolute().rglob("*.py")):

            if any(part in ("build", ".venv", "__pycache__") for part in path.parts):

                continue

            if path.is_symlink():

                raise ValueError(f"Immutable source cannot be a symlink: {path}.")

            files[str(path)] = path.read_bytes()

    return files


def module_names(files: dict[str, bytes], packages: Mapping[str, Path]) -> dict[str, str]:
    """
    Maps captured package sources to their import names.
    """

    modules: dict[str, str] = {}

    for package, root in packages.items():

        for filename in files:

            if not Path(filename).is_relative_to(root.absolute()):

                continue

            relative = Path(filename).relative_to(root.absolute())
            parts = relative.with_suffix("").parts
            suffix = parts[:-1] if parts[-1] == "__init__" else parts
            modules[".".join((package, *suffix))] = filename

    return modules


def distribution_versions(distributions: tuple[str, ...]) -> dict[str, str]:
    """
    Pins the environment independently of the bundled owned source.
    """

    versions = {"python": sys.version}

    for name in distributions:

        try:

            versions[name] = metadata.version(name)

        except metadata.PackageNotFoundError:

            versions[name] = "not-installed"

    return versions


def worker_command(bundle: Path, header: Path, index: str) -> tuple[str, ...]:
    """
    Shares one isolated command across direct, local and rendered array execution.
    """

    digest = bundle.stem.removeprefix("runtime-")

    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):

        raise ValueError("Runtime bundle requires a content-addressed filename.")

    return (
        sys.executable,
        "-I",
        "-c",
        BOOTSTRAP,
        str(bundle),
        digest,
        str(header),
        index,
    )


def dispatch_workers(
    bundle: Path,
    header: Path,
    count: int,
    request: "ExecutionRequest",
    logs: Path,
    *,
    afterok: str | None = None,
) -> Submission | None:
    """
    Dispatches identical isolated commands with one concurrency limit for every backend.
    """

    if count < 1:

        raise ValueError("An execution inventory must contain at least one task.")

    workspace = Path(__file__).resolve().parents[2]
    command = worker_command(bundle, header, "1")

    if request.backend != "slurm":

        if request.dry_run:

            return None

        statuses = run_commands(
            (worker_command(bundle, header, str(index)) for index in range(1, count + 1)),
            1 if request.backend == "serial" else request.workers,
            {**os.environ, **numerical_thread_environment()},
        )

        if any(status != 0 for status in statuses):

            raise RuntimeError(f"Immutable worker exit codes: {statuses}.")

        return None

    resources = resources_for(request)
    script = render_array(
        ExecutionContext(workspace, workspace, logs, request.python_module, "scientific_workers"),
        command,
        len(command) - 1,
        resources,
    )

    if request.export_script is not None:

        destination = Path(request.export_script)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(script, encoding="utf-8")

    if request.dry_run:

        print(script)
        return None

    logs.mkdir(parents=True, exist_ok=True)
    return submit_array(script, count, resources, wait=request.wait, afterok=afterok)
