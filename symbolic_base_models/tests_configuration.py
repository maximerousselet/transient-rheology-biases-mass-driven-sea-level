"""
Checks initial data configuration, reuse, and failures without touching scientific outputs.
"""

from pathlib import Path
from subprocess import run
from sys import executable

from pytest import MonkeyPatch, mark, raises

from symbolic_base_models import paths, save_base_model
from symbolic_base_models.configuration import configure_data_root, parse_data_root, read_data_root


def test_initial_configuration_and_reuse(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """
    Prompts once, creates common_data, and preserves the chosen location on subsequent runs.
    """

    config = tmp_path / "data_path.txt"
    root = tmp_path / "data parent"
    answers = iter([str(root)])

    def answer(unused_prompt: str) -> str:
        """
        Supplies one human choice and fails if setup prompts again.
        """

        return next(answers)

    monkeypatch.setattr("builtins.input", answer)

    assert configure_data_root(config_file=config) == root / "common_data"
    assert (root / "common_data").is_dir()
    original = config.read_bytes()
    modified = config.stat().st_mtime_ns
    monkeypatch.chdir(tmp_path.parent)

    assert configure_data_root(config_file=config) == root / "common_data"
    assert read_data_root(config_file=config) == root
    assert config.read_bytes() == original
    assert config.stat().st_mtime_ns == modified


def test_existing_configuration_keeps_legacy_parent_convention(tmp_path: Path) -> None:
    """
    Reuses existing data_path.txt files without appending common_data twice or rewriting them.
    """

    config = tmp_path / "data_path.txt"
    config.write_text(str(tmp_path), encoding="utf-8")

    assert configure_data_root(config_file=config) == tmp_path / "common_data"
    assert config.read_text(encoding="utf-8") == str(tmp_path)


def test_explicit_initial_data_parent(tmp_path: Path) -> None:
    """
    Supports noninteractive setup and refuses an accidental change to existing configuration.
    """

    config = tmp_path / "data_path.txt"

    assert configure_data_root(config_file=config, data_parent=tmp_path) == tmp_path / "common_data"
    assert configure_data_root(config_file=config, data_parent=tmp_path) == tmp_path / "common_data"

    with raises(ValueError, match="already configured"):

        configure_data_root(config_file=config, data_parent=tmp_path / "different")


@mark.parametrize(
    "value", ["", "\n", "relative/path", "/first\n/second\n", "/first\n\n", "\n/first"]
)
def test_invalid_data_configuration(value: str, tmp_path: Path) -> None:
    """
    Rejects ambiguous paths before creating a data directory or importing scientific code.
    """

    config = tmp_path / "data_path.txt"
    config.write_text(value, encoding="utf-8")

    with raises(ValueError):

        read_data_root(config_file=config)

    assert not (tmp_path / "common_data").exists()


@mark.parametrize("location", ["parent", "common_data"])
def test_data_location_cannot_be_a_file(tmp_path: Path, location: str) -> None:
    """
    Reports files occupying either directory in the configured data location.
    """

    root = tmp_path / "data"
    occupied = root if location == "parent" else root / "common_data"
    occupied.parent.mkdir(parents=True, exist_ok=True)
    occupied.write_text("occupied", encoding="utf-8")

    with raises(NotADirectoryError):

        parse_data_root(str(root))


def test_missing_configuration_reports_setup_command(tmp_path: Path) -> None:
    """
    Explains initial setup rather than resolving a missing file against the current directory.
    """

    with raises(FileNotFoundError, match="bootstrap.sh"):

        read_data_root(config_file=tmp_path / "missing.txt")


def test_setup_entry_point_without_scientific_dependencies(tmp_path: Path) -> None:
    """
    Configures a fresh source tree from another directory using only the standard library.
    """

    source = Path(__file__).parent / "symbolic_base_models" / "configuration.py"
    workspace = tmp_path / "workspace"
    script = workspace / "symbolic_base_models" / "symbolic_base_models" / "configuration.py"
    script.parent.mkdir(parents=True)
    script.write_bytes(source.read_bytes())
    root = tmp_path / "scientific inputs"
    command = [executable, "-S", str(script)]
    first = run(
        [*command, "--data-parent", str(root)],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    second = run(
        command,
        cwd=tmp_path.parent,
        input="",
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert str(root / "common_data") in second.stdout
    assert (workspace / "data_path.txt").read_text(encoding="utf-8") == f"{root}\n"


def test_noninteractive_missing_choice_fails_clearly(tmp_path: Path) -> None:
    """
    Fails without creating configuration when a first setup receives no human choice.
    """

    source = Path(__file__).parent / "symbolic_base_models" / "configuration.py"
    script = tmp_path / "library" / "package" / "configuration.py"
    script.parent.mkdir(parents=True)
    script.write_bytes(source.read_bytes())
    result = run(
        [executable, "-S", str(script)],
        cwd=tmp_path,
        input="",
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 1
    assert "--data-parent" in result.stderr
    assert not (tmp_path / "data_path.txt").exists()


def test_output_layout(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """
    Checks category separation, ownership, external exports and rejection of legacy saves.
    """

    monkeypatch.setattr(paths, "DATA_PATH", tmp_path / "common_data")

    for usage in ("mandatory_tests", "scientific_tests", "scripts"):

        for kind in ("data", "figures"):

            directory = paths.output_directory("alna", usage, kind)
            assert directory == paths.DATA_PATH / kind / usage / "alna"
            paths.validate_output_directory(directory / "nested", "alna", kind)
            assert not directory.exists()

    paths.validate_output_directory(tmp_path / "export", "alna")
    paths.validate_output_directory(paths.DATA_PATH / "tmp/test-run", "alna")
    paths.validate_output_directory(paths.DATA_PATH / "tmp/figure-preview", "alna", "figures")

    for relative in ("alna", "data/alna", "data/scripts/load_models", "data/unknown/alna"):

        with raises(ValueError, match="Configured outputs"):

            paths.validate_output_directory(paths.DATA_PATH / relative, "alna")

    with raises(ValueError, match="identifier"):

        paths.output_directory("../alna")


def test_persistent_save_layout(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """
    Checks actual JSON saves and symlink rejection within a temporary configured root.
    """

    monkeypatch.setattr(paths, "DATA_PATH", tmp_path / "common_data")
    directory = paths.output_directory("symbolic_base_models", "mandatory_tests")
    save_base_model({"value": 1}, "example", directory)
    assert (directory / "example.json").is_file()

    with raises(ValueError, match="Configured outputs"):

        save_base_model({}, "example", paths.DATA_PATH / "legacy")

    (directory / "escape").symlink_to(tmp_path, target_is_directory=True)

    with raises(ValueError, match="symlinks"):

        save_base_model({}, "example", directory / "escape")


def test_temporary_exports_preserve_ownership_checks(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """
    Rejects temporary symlinks into another library or outside configured storage.
    """

    root = tmp_path / "common_data"
    monkeypatch.setattr(paths, "DATA_PATH", root)
    temporary = root / "tmp"
    temporary.mkdir(parents=True)
    (temporary / "other-library").symlink_to(root / "data/scripts/load_models")
    (temporary / "outside").symlink_to(tmp_path)

    with raises(ValueError, match="different library"):

        paths.validate_output_directory(temporary / "other-library", "alna")

    with raises(ValueError, match="symlinks"):

        paths.validate_output_directory(temporary / "outside", "alna")
