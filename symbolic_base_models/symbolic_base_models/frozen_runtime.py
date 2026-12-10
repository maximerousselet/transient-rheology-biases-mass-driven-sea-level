"""
Loads authenticated scientific source bytes while preserving logical resource locations.
"""

import builtins
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import io
import json
import linecache
import sys
import zipfile
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from types import FunctionType, ModuleType

__all__ = [
    "SourceModule",
    "FrozenSources",
    "source_digest",
    "source_files",
    "install",
    "launch",
]


@dataclass(frozen=True)
class SourceModule:
    """
    Associates an owned import with immutable source and its original resource directory.
    """

    filename: str
    payload: bytes
    package: bool


class FrozenSources(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """
    Serves owned imports exclusively from memory, including imports made late in execution.
    """

    def __init__(self, modules: dict[str, SourceModule], files: dict[str, bytes]) -> None:
        self.modules = modules
        self.files = files
        self.packages = {name.split(".")[0] for name in modules}

    def find_spec(
        self,
        fullname: str,
        unused_path: object = None,
        unused_target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        """
        Refuses checkout fallback for an absent owned module.
        """

        if fullname.split(".")[0] not in self.packages:

            return None

        source = self.modules.get(fullname)

        if source is None:

            raise ModuleNotFoundError(f"Module is absent from the immutable bundle: {fullname}.")

        return importlib.util.spec_from_file_location(
            fullname,
            source.filename,
            loader=self,
            submodule_search_locations=(
                [str(Path(source.filename).parent)] if source.package else None
            ),
        )

    def exec_module(self, module: ModuleType) -> None:
        """
        Executes verified resident bytes without reopening source or writing bytecode.
        """

        source = self.modules[module.__name__]
        text = importlib.util.decode_source(source.payload)
        linecache.cache[source.filename] = (
            len(source.payload),
            None,
            text.splitlines(keepends=True),
            source.filename,
        )
        module.__dict__.setdefault("__builtins__", vars(builtins))
        FunctionType(compile(source.payload, source.filename, "exec"), module.__dict__)()

    def get_source(self, fullname: str) -> str:
        """
        Gives inspection tools the same source that was executed.
        """

        return importlib.util.decode_source(self.modules[fullname].payload)


@dataclass
class RuntimeState:
    """
    Holds the single process-local immutable runtime.
    """

    sources: FrozenSources | None = None
    versions: dict[str, str] | None = None


STATE = RuntimeState()


def distribution_version(name: str) -> str:
    """
    Reuses a bootstrap-verified installed version only inside immutable execution.
    """

    if STATE.versions is not None:

        if name not in STATE.versions:

            raise ValueError(f"Distribution is not pinned by the immutable runtime: {name}.")

        return STATE.versions[name]

    try:

        return metadata.version(name)

    except metadata.PackageNotFoundError:

        return "not-installed"


def source_digest(path: Path) -> str | None:
    """
    Returns a bundle source digest, or None outside frozen execution.
    """

    if STATE.sources is None:

        return None

    value = STATE.sources.files.get(str(path.absolute()))

    if value is None:

        raise ValueError(f"Source path is absent from the immutable bundle: {path}.")

    return hashlib.sha256(value).hexdigest()


def source_files(directory: Path, recursive: bool = True) -> tuple[Path, ...] | None:
    """
    Enumerates immutable source identities in memory, never the mutable checkout.
    """

    if STATE.sources is None:

        return None

    root = directory.absolute()
    selected = tuple(
        sorted(
            Path(name)
            for name in STATE.sources.files
            if Path(name).is_relative_to(root) and (recursive or Path(name).parent == root)
        )
    )

    if not selected:

        raise ValueError(f"Source inventory is absent from the immutable bundle: {root}.")

    return selected


def string_mapping(value: object) -> dict[str, str]:
    """
    Validates string-keyed string metadata at the bundle boundary.
    """

    if not isinstance(value, dict) or any(
        not isinstance(key, str) or not isinstance(item, str) for key, item in value.items()
    ):

        raise ValueError("Invalid bundle string mapping.")

    return value


def install(payload: bytes) -> FrozenSources:
    """
    Installs a verified bundle into an otherwise fresh interpreter exactly once.
    """

    if STATE.sources is not None:

        raise RuntimeError("An immutable runtime is already installed.")

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:

        manifest: object = json.loads(archive.read("manifest.json"))

        if not isinstance(manifest, dict) or manifest.get("schema") != "frozen-python/v1":

            raise ValueError("Invalid immutable runtime schema.")

        versions = string_mapping(manifest.get("versions"))

        if versions.pop("python", None) != sys.version:

            raise ValueError("Immutable runtime interpreter does not match.")

        for name, expected in versions.items():

            try:

                actual = metadata.version(name)

            except metadata.PackageNotFoundError:

                actual = "not-installed"

            if actual != expected:

                raise ValueError(f"Immutable runtime distribution does not match: {name}.")

        files = {
            name: archive.read(member)
            for name, member in string_mapping(manifest.get("files")).items()
        }
        modules: dict[str, SourceModule] = {}

        for name, filename in string_mapping(manifest.get("modules")).items():

            modules[name] = SourceModule(
                filename, files[filename], Path(filename).name == "__init__.py"
            )

    finder = FrozenSources(modules, files)
    occupied = [
        name for name in sys.modules if name.split(".")[0] in finder.packages and name != __name__
    ]

    if occupied:

        raise RuntimeError("Owned modules were imported before immutable runtime installation.")

    STATE.sources = finder
    STATE.versions = versions
    sys.meta_path.insert(0, finder)
    return finder


def launch(payload: bytes, bundle_sha256: str, header_path: str, index: int) -> None:
    """
    Authenticates execution metadata before importing its owned consumer callback.
    """

    if hashlib.sha256(payload).hexdigest() != bundle_sha256:

        raise ValueError("Immutable runtime checksum does not match.")

    finder = install(payload)
    records = __import__("symbolic_base_models.indexed_records", fromlist=["read_record"])
    selected = records.read_record(Path(header_path), index)
    entrypoint = selected.metadata.get("entrypoint")

    if selected.metadata.get("bundle_sha256") != bundle_sha256 or not isinstance(entrypoint, str):

        raise ValueError("Execution descriptor has the wrong immutable runtime binding.")

    module_name, separator, function_name = entrypoint.partition(":")

    if not separator or module_name not in finder.modules:

        raise ValueError("Execution callback must belong to the immutable runtime.")

    module = __import__(module_name, fromlist=[function_name])
    function = getattr(module, function_name)
    function(selected)
