"""
Checks mission configuration and bounded numerical processing without network access.
"""

import hashlib
import tarfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pyGFOToolbox import GRACESHFile
from pyGFOToolbox.config import input_cache_dir, read_mission_root, resource_dir, test_data_dir
from pyGFOToolbox.gmt_support import require_gmt, require_native_gmt
from pyGFOToolbox.resources import (
    Resource,
    fetch_resource,
    install_archive,
    matches_resource,
    verify_workspace_inputs,
)
from pyGFOToolbox.sh import ewh_sh2geopotential_sh, geopotential_sh2ewh_sh


def test_configured_mission_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Uses the configured parent regardless of the launch directory.
    """

    configuration = tmp_path / "data_path.txt"
    configuration.write_text(str(tmp_path) + "\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path.parent)
    assert (
        read_mission_root(configuration)
        == tmp_path / "common_data" / "data" / "scripts" / "pygfotoolbox" / "GRACE(-FO)"
    )


def test_legacy_mission_migration(tmp_path: Path) -> None:
    """
    Reads legacy inputs until migration and prefers the new root once it exists.
    """

    configuration = tmp_path / "data_path.txt"
    configuration.write_text(str(tmp_path) + "\n", encoding="utf-8")
    legacy = tmp_path / "common_data" / "GRACE(-FO)"
    legacy.mkdir(parents=True)
    assert read_mission_root(configuration) == legacy
    mission = tmp_path / "common_data" / "data" / "scripts" / "pygfotoolbox" / "GRACE(-FO)"
    mission.mkdir(parents=True)
    assert read_mission_root(configuration) == mission


@pytest.mark.parametrize("value", ["", "relative/path", "/one\n/two\n", "\n"])
def test_invalid_data_configuration(tmp_path: Path, value: str) -> None:
    """
    Rejects incomplete or ambiguous configuration rather than falling back to source.
    """

    configuration = tmp_path / "data_path.txt"
    configuration.write_text(value, encoding="utf-8")

    with pytest.raises(ValueError):

        read_mission_root(configuration)


def test_missing_data_configuration(tmp_path: Path) -> None:
    """
    Reports missing configuration explicitly.
    """

    with pytest.raises(FileNotFoundError):

        read_mission_root(tmp_path / "missing.txt")


def test_file_valued_data_root(tmp_path: Path) -> None:
    """
    Rejects a file at the expected common_data directory.
    """

    (tmp_path / "common_data").write_text("occupied", encoding="utf-8")
    configuration = tmp_path / "data_path.txt"
    configuration.write_text(str(tmp_path), encoding="utf-8")

    with pytest.raises(NotADirectoryError):

        read_mission_root(configuration)


def test_fixture_ewh_conversion() -> None:
    """
    Preserves coefficient layout and values through a centimetre EWH round trip.
    """

    fixture = (
        Path(test_data_dir) / "GRACE-FO CSR RL06.2" / "GSM-2_2019213-2019243_GRFO_UTCSR_BB01_0602"
    )
    coefficients = GRACESHFile(str(fixture)).read_data().droplevel("date")
    converted = geopotential_sh2ewh_sh(coefficients)
    restored = ewh_sh2geopotential_sh(converted)
    pd.testing.assert_index_equal(converted.index, coefficients.index)
    assert converted.shape == coefficients.shape
    assert np.isfinite(converted.to_numpy()).all()
    np.testing.assert_allclose(restored.to_numpy(), coefficients.to_numpy(), rtol=1e-13, atol=0)


def test_missing_gmt_extra() -> None:
    """
    Rejects optional plotting before importing an unavailable engine.
    """

    with patch("pyGFOToolbox.gmt_support.find_spec", return_value=None):

        with pytest.raises(RuntimeError, match="bootstrap.sh --gmt"):

            require_gmt()


def test_missing_native_gmt(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Rejects --gmt when the native program is absent.
    """

    monkeypatch.setenv("PATH", "")

    with pytest.raises(RuntimeError, match="Install GMT first"):

        require_native_gmt()


def test_resource_fetch_and_checksum(tmp_path: Path) -> None:
    """
    Verifies downloaded bytes and never overwrites an existing scientific input.
    """

    content = b"reproducible scientific input\n"
    source = tmp_path / "upstream.dat"
    source.write_bytes(content)
    resource = Resource(
        hashlib.sha256(content).hexdigest(), len(content), Path("inputs/data.dat"), source.as_uri()
    )
    root = tmp_path / "mission"
    fetch_resource(resource, root)
    assert matches_resource(root / resource.path, resource)

    with pytest.raises(FileExistsError):

        fetch_resource(resource, root)

    assert (root / resource.path).read_bytes() == content
    assert not list((root / resource.path).parent.glob("*.download"))


def test_bad_resource_download(tmp_path: Path) -> None:
    """
    Removes failed downloads without publishing incorrect scientific bytes.
    """

    source = tmp_path / "bad.dat"
    source.write_bytes(b"incorrect")
    resource = Resource("0" * 64, 9, Path("inputs/data.dat"), source.as_uri())
    root = tmp_path / "mission"

    with pytest.raises(ValueError, match="checksum mismatch"):

        fetch_resource(resource, root)

    assert not (root / resource.path).exists()
    assert not list((root / resource.path).parent.glob("*.download"))


def test_archive_resource_restoration(tmp_path: Path) -> None:
    """
    Restores only verified resource members and rejects subsequent changed inputs.
    """

    source = tmp_path / "input.dat"
    content = b"pinned scientific input\n"
    source.write_bytes(content)
    resource = Resource(hashlib.sha256(content).hexdigest(), len(content), Path("inputs/a.dat"), "")
    archive_path = tmp_path / "resources.tar.gz"

    with tarfile.open(archive_path, "w:gz") as archive:

        archive.add(source, arcname=resource.path.as_posix())
        archive.add(source, arcname="unrequested.dat")

    archive_content = archive_path.read_bytes()
    archive_resource = Resource(
        hashlib.sha256(archive_content).hexdigest(),
        len(archive_content),
        Path("archive.tar.gz"),
        "",
    )
    root = tmp_path / "mission"

    with (
        patch("pyGFOToolbox.resources.read_archive", return_value=archive_resource),
        patch("pyGFOToolbox.resources.read_resources", return_value=[resource]),
    ):

        install_archive(archive_path, root)
        assert (root / resource.path).read_bytes() == content
        assert not (root / "unrequested.dat").exists()
        (root / resource.path).write_bytes(b"changed")

        with pytest.raises(ValueError, match="Existing scientific resource checksum mismatch"):

            install_archive(archive_path, root)

    assert (root / resource.path).read_bytes() == b"changed"


def test_regeneration_inputs_are_in_workspace() -> None:
    """
    Requires verified workspace inputs independently of saved common_data test products.
    """

    package = Path(__file__).resolve().parents[1] / "pyGFOToolbox"

    for directory in (input_cache_dir, resource_dir, test_data_dir):

        assert Path(directory).resolve().is_relative_to(package)

    verify_workspace_inputs()
