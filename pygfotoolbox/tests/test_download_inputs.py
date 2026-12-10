"""
Checks bounded discovery, validated transfers and preservation without live credentials.
"""

import datetime as dt
import fcntl
import gzip
import json
from email.message import Message
from io import BytesIO
from pathlib import Path
from ssl import SSLCertVerificationError
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import OpenerDirector, build_opener

import pandas as pd
import pytest

from pyGFOToolbox import GRACECollectionSH
from pyGFOToolbox.config import test_data_dir
from pyGFOToolbox.download_inputs import (
    Product,
    TransferPolicy,
    discover,
    download_products,
    fetch,
    fetch_with_retries,
    load_plan,
    main,
    sources,
)
from pyGFOToolbox.processing.filter import filter_by_unused_dates


def fixture_product() -> tuple[Path, str]:
    """
    Selects a pinned complete degree-96 coefficient file.
    """

    path = sorted(Path(test_data_dir).rglob("GSM-2_*"))[0]
    return path, str(Path("GSM/RL06.2/CSR") / path.name)


@pytest.mark.parametrize("compressed", [False, True])
def test_transfer_and_preservation(tmp_path: Path, compressed: bool) -> None:
    """
    Reloads exact or compressed coefficients and refuses to replace existing products.
    """

    fixture, relative = fixture_product()
    upstream = tmp_path / (fixture.name + (".gz" if compressed else ""))
    payload = fixture.read_bytes()
    upstream.write_bytes(gzip.compress(payload) if compressed else payload)
    root = tmp_path / "snapshot/Data"
    product = Product(upstream.as_uri(), relative)
    record = fetch(product, root, build_opener())
    assert record["size"] == len(payload)
    assert (root / relative).read_bytes() == payload

    with pytest.raises(FileExistsError):

        fetch(product, root, build_opener())

    assert (root / relative).read_bytes() == payload
    assert not list((root.parent / "staging").iterdir())


@pytest.mark.parametrize("payload", [b"<html>Login required</html>", b"", b"GRCOF2 2 0 0 0\n"])
def test_reject_invalid_transfer(tmp_path: Path, payload: bytes) -> None:
    """
    Rejects login pages and truncated products without publishing a monthly file.
    """

    fixture, relative = fixture_product()
    upstream = tmp_path / fixture.name
    upstream.write_bytes(payload)
    root = tmp_path / "snapshot/Data"

    with pytest.raises((ValueError, IndexError)):

        fetch(Product(upstream.as_uri(), relative), root, build_opener())

    assert not (root / relative).exists()
    assert not list((root.parent / "staging").iterdir())


def test_failed_network_and_unsafe_destination(tmp_path: Path) -> None:
    """
    Propagates transfer failure and prevents destination traversal.
    """

    root = tmp_path / "snapshot/Data"
    product = Product((tmp_path / "missing").as_uri(), "GSM/missing")

    with pytest.raises(OSError):

        fetch(product, root, build_opener())

    assert not list((root.parent / "staging").iterdir())

    with pytest.raises(ValueError, match="beneath"):

        fetch(Product(product.url, "../escape"), root, build_opener())


def test_nasa_discovery_filters_and_paginates(tmp_path: Path) -> None:
    """
    Selects direct GSM degree-96 links and follows complete metadata pages.
    """

    name = "GSM-2_2024001-2024031_GRFO_UTCSR_BB01_0603"
    url = "https://archive.podaac.earthdata.nasa.gov/collection/" + name
    links = [
        {"rel": "http://esipfed.org/ns/fedsearch/1.1/data#", "href": url},
        {"rel": "http://esipfed.org/ns/fedsearch/1.1/data#", "href": url.replace("GSM", "GAC")},
        {"rel": "http://esipfed.org/ns/fedsearch/1.1/data#", "href": url.replace("BB01", "BA01")},
        {"rel": "http://esipfed.org/ns/fedsearch/1.1/data#", "href": url, "inherited": True},
    ]
    first = tmp_path / "first.json"
    first.write_text(json.dumps({"feed": {"entry": [{"links": links}] * 2000}}))
    last = tmp_path / "last.json"
    last.write_text(json.dumps({"feed": {"entry": []}}))

    with patch(
        "urllib.request.OpenerDirector.open", side_effect=[first.open("rb"), last.open("rb")]
    ) as opened:

        products = discover(sources()[1], dt.date(2024, 1, 1), dt.date(2024, 1, 31))

    assert products == [Product(url, "GSM/RL06.3/CSR/" + name)]
    assert "page_num=2" in opened.call_args.args[0]


def test_graz_discovery_bounds_and_empty_failure(tmp_path: Path) -> None:
    """
    Selects monthly n96 coefficients while excluding parent paths and out-of-range dates.
    """

    index = tmp_path / "index.html"
    index.write_text(
        '<a href="ITSG-Grace2018_n96_2016-01.gfc">one</a>'
        '<a href="ITSG-Grace2018_n96_2016-02.gfc">two</a>'
        '<a href="../escape_n96_2016-01.gfc">unsafe</a>'
    )
    source = sources()[-2]

    with patch("urllib.request.OpenerDirector.open", return_value=index.open("rb")):

        products = discover(source, dt.date(2016, 1, 1), dt.date(2016, 1, 31))

    assert len(products) == 1
    assert products[0].relative == "GSM/Grace2018/ITSG/ITSG-Grace2018_n96_2016-01.gfc"

    with patch("urllib.request.OpenerDirector.open", return_value=index.open("rb")):

        with pytest.raises(ValueError, match="No degree-96"):

            discover(source, dt.date(2025, 1, 1), dt.date(2025, 1, 31))


def test_cli_success_and_failure_manifests(tmp_path: Path) -> None:
    """
    Writes provenance and success only for a complete validated snapshot.
    """

    fixture, relative = fixture_product()
    product = Product(fixture.as_uri(), relative)
    output = tmp_path / "run"
    arguments = [
        "download",
        "--end-date",
        "2024-01-31",
        "--output",
        str(output),
        "--source",
        "ITSG-Grace2018",
    ]

    with (
        patch("sys.argv", arguments),
        patch("pyGFOToolbox.download_inputs.mission_dir", str(tmp_path)),
        patch("pyGFOToolbox.download_inputs.discover", return_value=[product]),
    ):

        main()

    assert (output / "SUCCESS").exists()
    assert json.loads((output / "downloads.json").read_text())[0]["relative"] == relative
    assert (output / "plan.json").exists()
    failed = tmp_path / "failed"
    arguments[4] = str(failed)

    with (
        patch("sys.argv", arguments),
        patch("pyGFOToolbox.download_inputs.mission_dir", str(tmp_path)),
        patch("pyGFOToolbox.download_inputs.discover", return_value=[product]),
        patch("pyGFOToolbox.download_inputs.fetch", side_effect=OSError("transfer failed")),
    ):

        with pytest.raises(RuntimeError, match="1 product"):

            main()

    assert not (failed / "SUCCESS").exists()


def test_missing_monthly_coverage_fails() -> None:
    """
    Prevents treating months absent from the pinned coverage table as fully observed.
    """

    collection = GRACECollectionSH()
    collection.centers = ["CSR"]
    collection.data = pd.DataFrame(
        {"C": [1.0], "S": [0.0]},
        index=pd.MultiIndex.from_tuples(
            [(dt.date(2020, 2, 15), 2, 0)], names=["date", "degree", "order"]
        ),
    )
    collection.update()
    coverage = pd.DataFrame({"CSR": [0]}, index=pd.to_datetime(["2020-01-15"]))

    with patch(
        "pyGFOToolbox.processing.filter.filter_unused_dates.read_unused_dates",
        return_value=coverage,
    ):

        with pytest.raises(ValueError, match="does not cover requested monthly epochs"):

            filter_by_unused_dates(collection)


def test_parallel_transfers(tmp_path: Path) -> None:
    """
    Downloads distinct files concurrently and records every validated result in plan order.
    """

    fixtures = sorted(Path(test_data_dir).rglob("GSM-2_*"))[:4]
    products = [Product(path.as_uri(), "GSM/RL06.2/CSR/" + path.name) for path in fixtures]
    output = tmp_path / "snapshot"
    output.mkdir()
    download_products(products, output, None, workers=3)
    records = json.loads((output / "downloads.json").read_text())
    assert [record["relative"] for record in records] == [product.relative for product in products]
    assert all((output / "Data" / product.relative).exists() for product in products)


class InterruptedResponse(BytesIO):
    """
    Delivers partial bytes before a socket timeout during the response body.
    """

    def __init__(self, payload: bytes) -> None:
        super().__init__(payload)
        self.headers = {"Content-Length": str(len(payload))}
        self.interrupted = False

    def read(self, size: int | None = -1) -> bytes:
        """
        Fails after the first partial chunk, matching the observed read-timeout failure.
        """

        if self.interrupted:

            raise TimeoutError("Read timed out.")

        self.interrupted = True
        return super().read(100 if size is None or size < 0 else min(size, 100))


def test_midstream_timeout_restarts_cleanly(tmp_path: Path) -> None:
    """
    Retries partial body reads from fresh staging and preserves complete coefficient bytes.
    """

    fixture, relative = fixture_product()
    opener = build_opener()
    response = opener.open(fixture.as_uri())

    with (
        patch(
            "urllib.request.OpenerDirector.open",
            side_effect=[
                InterruptedResponse(fixture.read_bytes()),
                TimeoutError("Slow."),
                response,
            ],
        ) as opened,
        patch("pyGFOToolbox.download_inputs.time.sleep") as slept,
    ):

        fetch_with_retries(
            Product(fixture.as_uri(), relative),
            tmp_path / "snapshot/Data",
            opener,
            TransferPolicy(attempts=4, timeout=7, retry_delay=2),
        )

    assert [call.args[0] for call in slept.call_args_list] == [2, 4]
    assert all(call.kwargs["timeout"] == 7 for call in opened.call_args_list)
    assert (tmp_path / "snapshot/Data" / relative).read_bytes() == fixture.read_bytes()
    assert not list((tmp_path / "snapshot/staging").iterdir())


@pytest.mark.parametrize(
    ("error", "attempts"),
    [
        (TimeoutError("Slow."), 3),
        (HTTPError("https://example.test", 503, "Unavailable", Message(), None), 3),
        (HTTPError("https://example.test", 401, "Unauthorized", Message(), None), 1),
        (FileNotFoundError("Missing local file."), 1),
        (ValueError("Invalid coefficients."), 1),
        (URLError(SSLCertVerificationError("Untrusted certificate.")), 1),
    ],
)
def test_bounded_transient_retries(tmp_path: Path, error: Exception, attempts: int) -> None:
    """
    Bounds transient retries and immediately exposes authentication, certificate and data errors.
    """

    with (
        patch("pyGFOToolbox.download_inputs.fetch", side_effect=error) as transferred,
        patch("pyGFOToolbox.download_inputs.time.sleep") as slept,
    ):

        with pytest.raises(type(error)):

            fetch_with_retries(
                Product("https://example.test/file", "GSM/file"),
                tmp_path,
                build_opener(),
                TransferPolicy(attempts=3),
            )

    assert transferred.call_count == attempts
    assert slept.call_count == attempts - 1


def test_failed_batch_keeps_other_successes_and_resumes(tmp_path: Path) -> None:
    """
    Saves successes after another worker fails, then reuses both recorded and orphaned products.
    """

    fixtures = sorted(Path(test_data_dir).rglob("GSM-2_*"))[:3]
    products = [Product(path.as_uri(), "GSM/RL06.2/CSR/" + path.name) for path in fixtures]
    output = tmp_path / "snapshot"
    output.mkdir()
    original = fetch

    def interrupted(
        product: Product, root: Path, opener: OpenerDirector, timeout: float
    ) -> dict[str, str | int]:
        """
        Fails one product while allowing another worker to publish a valid monthly file.
        """

        if product == products[0]:

            raise TimeoutError("Slow upstream.")

        return original(product, root, opener, timeout)

    with patch("pyGFOToolbox.download_inputs.fetch", side_effect=interrupted):

        with pytest.raises(RuntimeError, match="1 product"):

            download_products(products[:2], output, None, 2, TransferPolicy(2, 120, 0))

    assert not (output / "SUCCESS").exists()
    assert (
        json.loads((output / "downloads.json").read_text())[0]["relative"] == products[1].relative
    )
    original(products[2], output / "Data", build_opener())
    # The third file models completion after an old ordered progress writer stopped recording.

    with patch("pyGFOToolbox.download_inputs.fetch", wraps=fetch) as transferred:

        download_products(products, output, None, 2, resume=True)

    assert transferred.call_count == 1
    assert transferred.call_args.args[0] == products[0]
    assert (output / "SUCCESS").exists()
    assert len(json.loads((output / "downloads.json").read_text())) == 3


def test_resume_preserves_conflicting_identity(tmp_path: Path) -> None:
    """
    Never replaces altered data or drops its original checksum after a failed resume.
    """

    fixture, relative = fixture_product()
    product = Product(fixture.as_uri(), relative)
    output = tmp_path / "snapshot"
    output.mkdir()
    download_products([product], output, None, 1)
    target = output / "Data" / relative
    # Whitespace keeps the parsed coefficients valid while changing their recorded identity.
    target.write_bytes(target.read_bytes() + b"\n")
    retained = target.read_bytes()
    inventory = (output / "downloads.json").read_bytes()

    for _ in range(2):

        with pytest.raises(RuntimeError, match="1 product"):

            download_products([product], output, None, 1, resume=True)

        assert target.read_bytes() == retained
        assert (output / "downloads.json").read_bytes() == inventory
        assert not (output / "SUCCESS").exists()


def test_cli_resume_uses_saved_plan(tmp_path: Path) -> None:
    """
    Resumes an old snapshot without discovery or replacement of its original plan/options.
    """

    fixture, relative = fixture_product()
    product = Product(fixture.as_uri(), relative)
    output = tmp_path / "snapshot"
    output.mkdir()
    plan = json.dumps([{"url": product.url, "relative": product.relative}])
    (output / "plan.json").write_text(plan)
    (output / "options.json").write_text('{"end_date":"2024-01-31"}')
    original = fetch(product, output / "Data", build_opener())
    assert original["size"] == fixture.stat().st_size

    with (
        patch("sys.argv", ["download", "--resume", str(output)]),
        patch("pyGFOToolbox.download_inputs.mission_dir", str(tmp_path)),
        patch("pyGFOToolbox.download_inputs.discover", side_effect=AssertionError("Rediscovery.")),
        patch("pyGFOToolbox.download_inputs.fetch", side_effect=AssertionError("Redownload.")),
    ):

        main()

    assert (output / "plan.json").read_text() == plan
    assert (output / "options.json").read_text() == '{"end_date":"2024-01-31"}'
    assert (output / "SUCCESS").exists()


def test_resume_recovers_missing_recorded_file(tmp_path: Path) -> None:
    """
    Recreates an absent destination only when the transfer matches its recorded checksum.
    """

    fixture, relative = fixture_product()
    product = Product(fixture.as_uri(), relative)
    output = tmp_path / "snapshot"
    output.mkdir()
    download_products([product], output, None, 1)
    (output / "Data" / relative).unlink()
    download_products([product], output, None, 1, resume=True)
    assert (output / "Data" / relative).read_bytes() == fixture.read_bytes()
    assert (output / "SUCCESS").exists()


def test_snapshot_lock_preserves_active_owner(tmp_path: Path) -> None:
    """
    Refuses concurrent snapshot writers before touching completion or provenance metadata.
    """

    fixture, relative = fixture_product()
    (tmp_path / "SUCCESS").write_text("Existing marker.")

    with (tmp_path / ".download.lock").open("a") as lock:

        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        with pytest.raises(BlockingIOError):

            download_products([Product(fixture.as_uri(), relative)], tmp_path, None, 1)

    assert (tmp_path / "SUCCESS").read_text() == "Existing marker."


@pytest.mark.parametrize("relative", ["../escape", "/absolute", "Data/../../escape"])
def test_saved_plan_rejects_unsafe_paths(tmp_path: Path, relative: str) -> None:
    """
    Rejects unsafe saved destinations before resuming any transfers.
    """

    (tmp_path / "plan.json").write_text(
        json.dumps([{"url": "file:///unused", "relative": relative}])
    )

    with pytest.raises(ValueError, match="beneath"):

        load_plan(tmp_path)
