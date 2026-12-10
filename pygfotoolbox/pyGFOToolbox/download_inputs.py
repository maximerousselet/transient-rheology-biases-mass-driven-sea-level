"""
Downloads explicit degree-96 GSM snapshots without modifying retained data or pinned corrections.
"""

import argparse
import datetime as dt
import fcntl
import gzip
import hashlib
import json
import math
import netrc
import os
import re
import shutil
import socket
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from getpass import getpass
from html.parser import HTMLParser
from http.client import IncompleteRead
from http.cookiejar import CookieJar
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import local
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin, urlsplit
from urllib.request import (
    HTTPBasicAuthHandler,
    HTTPCookieProcessor,
    HTTPPasswordMgrWithDefaultRealm,
    OpenerDirector,
    build_opener,
)

import numpy as np

from .config import input_cache_dir, mission_dir
from .correction import read_low_degrees
from .grace_sh_file import GRACESHFile
from .processing.filter.filter_unused_dates import read_unused_dates
from .resources import verify_workspace_inputs

__all__ = [
    "NASA_GSM_PATTERN",
    "DirectoryLinks",
    "TransferSession",
    "TransferPolicy",
    "fetch_with_retries",
    "load_plan",
    "read_inventory",
    "transfer_products",
    "existing_record",
    "product_target",
    "retryable",
    "write_inventory",
    "argument_parser",
    "authentication_manager",
    "download_products",
    "Source",
    "Product",
    "sources",
    "discover",
    "fetch",
    "validate",
    "processing_coverage_end",
    "main",
]

NASA_GSM_PATTERN = r"GSM-2_\d{7}-\d{7}_(GRAC|GRFO)_(UTCSR|GFZOP|JPLEM)_BB01_060[03](\.gz)?"


@dataclass(frozen=True)
class Source:
    """
    Identifies a processing-compatible centre and release at its authoritative endpoint.
    """

    name: str
    centre: str
    release: str
    endpoint: str


@dataclass(frozen=True)
class Product:
    """
    Records an upstream monthly coefficient file and its retained relative destination.
    """

    url: str
    relative: str


@dataclass(frozen=True)
class TransferPolicy:
    """
    Bounds each file's attempts, socket timeout and exponential retry delay.
    """

    attempts: int = 4
    timeout: float = 120
    retry_delay: float = 2

    def __post_init__(self) -> None:
        """
        Rejects nonpositive attempt counts, timeouts and invalid delay values.
        """

        if (
            self.attempts < 1
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
            or not math.isfinite(self.retry_delay)
            or self.retry_delay < 0
        ):

            raise ValueError(
                "Require positive attempts/timeout and finite nonnegative retry delay."
            )


def product_target(product: Product, root: Path) -> Path:
    """
    Keeps monthly destinations below their data root without following symlink components.
    """

    relative = Path(product.relative)

    if relative.is_absolute() or ".." in relative.parts or not relative.parts:

        raise ValueError("Monthly destination must remain beneath the snapshot data root.")

    if root.is_symlink():

        raise ValueError("Monthly data root cannot be a symbolic link.")

    target = root

    for part in relative.parts:

        target = target / part

        if target.is_symlink():

            raise ValueError("Monthly destinations cannot contain symbolic links.")

    return target


def sources() -> list[Source]:
    """
    Lists the eight sources consumed by the four-centre scientific pipeline.
    """

    result = []

    for centre in ("CSR", "GFZ", "JPL"):

        result.extend(
            [
                Source(f"{centre}-GRACE", centre, "RL06", f"GRACE_GSM_L2_GRAV_{centre}_RL06"),
                Source(f"{centre}-GRACEFO", centre, "RL06.3", f"GRACEFO_L2_{centre}_MONTHLY_0063"),
            ]
        )

    for release in ("Grace2018", "Grace_operational"):

        endpoint = f"https://ftp.tugraz.at/pub/ITSG/GRACE/ITSG-{release}/monthly/monthly_n96/"
        result.append(Source(f"ITSG-{release}", "ITSG", release, endpoint))

    return result


class DirectoryLinks(HTMLParser):
    """
    Collects relative coefficient filenames from the public Graz directory index.
    """

    def __init__(self) -> None:
        super().__init__()
        self.names: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:

        if tag == "a":

            for key, value in attrs:

                if key == "href" and value and re.fullmatch(r"[\w.-]+_n96_\d{4}-\d{2}\.gfc", value):

                    self.names.append(value)


def discover(source: Source, start: dt.date, end: dt.date) -> list[Product]:
    """
    Discovers public metadata with date bounds, pagination and exact GSM/degree selection.
    """

    opener = build_opener()
    names: dict[str, str] = {}

    if source.centre == "ITSG":

        with opener.open(source.endpoint, timeout=60) as response:

            parser = DirectoryLinks()
            parser.feed(response.read().decode("utf-8"))

        for name in parser.names:

            month = dt.date.fromisoformat(name[-11:-4] + "-01")

            if start.replace(day=1) <= month <= end.replace(day=1):

                names[name] = urljoin(source.endpoint, name)

    else:

        page = 1

        while True:

            query = urlencode(
                {
                    "short_name": source.endpoint,
                    "page_size": 2000,
                    "page_num": page,
                    "sort_key": "start_date",
                    "temporal": f"{start}T00:00:00Z,{end}T23:59:59Z",
                }
            )

            with opener.open(
                "https://cmr.earthdata.nasa.gov/search/granules.json?" + query, timeout=60
            ) as response:

                entries = json.load(response)["feed"]["entry"]

            for entry in entries:

                for link in entry.get("links", []):

                    url = link.get("href", "")
                    name = Path(urlsplit(url).path).name

                    if (
                        link.get("rel", "").endswith("/data#")
                        and not link.get("inherited", False)
                        and urlsplit(url).scheme == "https"
                        and re.fullmatch(NASA_GSM_PATTERN, name)
                    ):

                        names[name] = url

            if len(entries) < 2000:

                break

            page += 1

    if not names:

        raise ValueError(f"No degree-96 GSM products found for {source.name} in {start}–{end}.")

    return [
        Product(url, str(Path("GSM") / source.release / source.centre / name.removesuffix(".gz")))
        for name, url in sorted(names.items())
    ]


def authentication_manager(prompt: bool) -> HTTPPasswordMgrWithDefaultRealm:
    """
    Uses Earthdata netrc credentials or explicit terminal prompts without persisting secrets.
    """

    credentials = None

    if not prompt:

        try:

            credentials = netrc.netrc().authenticators("urs.earthdata.nasa.gov")

        except FileNotFoundError:

            pass

    if prompt:

        credentials = (input("Earthdata username: ").strip(), "", getpass("Earthdata password: "))

    if not credentials or not credentials[0] or not credentials[2]:

        raise ValueError(
            "Earthdata credentials missing; use --prompt-credentials in your terminal."
        )

    manager = HTTPPasswordMgrWithDefaultRealm()
    manager.add_password(None, "https://urs.earthdata.nasa.gov", credentials[0], credentials[2])
    return manager


def validate(path: Path, product: Product) -> None:
    """
    Rejects malformed, truncated, misclassified or nonfinite degree-96 coefficient files.
    """

    if not path.stat().st_size:

        raise ValueError(f"Empty coefficient file: {path.name}.")

    try:

        monthly = GRACESHFile(str(path))
        monthly.sort_dataset_outdir()
        data = monthly.read_data()

    except (IndexError, AssertionError) as error:

        raise ValueError(f"Malformed coefficient file: {path.name}.") from error

    if monthly.to_ignore or Path(monthly.out_dir) != Path(product.relative).parent:

        raise ValueError(f"Unexpected coefficient centre, release or degree: {path.name}.")

    indices = {(degree, order) for degree in range(2, 97) for order in range(degree + 1)}

    if (
        len(data) != len(indices)
        or set(data.index.droplevel("date")) != indices
        or not np.isfinite(data.to_numpy()).all()
    ):

        raise ValueError(f"Invalid or incomplete degree-96 GSM coefficients: {path.name}.")


def fetch(
    product: Product, root: Path, opener: OpenerDirector, timeout: float = 120
) -> dict[str, str | int]:
    """
    Transfers and validates one product, then creates its destination without replacement.
    """

    target = product_target(product, root)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = root.parent / "staging"
    staging.mkdir(exist_ok=True)

    with TemporaryDirectory(prefix="transfer-", dir=staging) as directory:

        temporary = Path(directory) / target.name
        wire = Path(directory) / (target.name + ".download")

        with opener.open(product.url, timeout=timeout) as response, wire.open("xb") as stream:

            shutil.copyfileobj(response, stream)
            length = response.headers.get("Content-Length")

        if length is not None and wire.stat().st_size != int(length):

            raise IncompleteRead(b"", int(length) - wire.stat().st_size)

        if urlsplit(product.url).path.endswith(".gz"):

            with gzip.open(wire, "rb") as compressed, temporary.open("xb") as stream:

                shutil.copyfileobj(compressed, stream)

        else:

            wire.rename(temporary)

        record = existing_record(product, temporary, None)
        os.link(temporary, target)
        return record


def existing_record(
    product: Product, path: Path, recorded: dict[str, str | int] | None
) -> dict[str, str | int]:
    """
    Validates complete coefficients and rejects changes to any previously recorded file identity.
    """

    validate(path, product)

    with path.open("rb") as stream:

        checksum = hashlib.file_digest(stream, "sha256").hexdigest()

    result = {**asdict(product), "sha256": checksum, "size": path.stat().st_size}

    if recorded is not None and result != recorded:

        raise ValueError(
            f"Existing product differs from its recorded identity: {product.relative}."
        )

    return result


def retryable(error: OSError | IncompleteRead) -> bool:
    """
    Retries transient HTTP/network failures while preserving authentication and local-file errors.
    """

    if isinstance(error, HTTPError):

        return error.code in (408, 429, 500, 502, 503, 504)

    if isinstance(error, URLError):

        return isinstance(error.reason, (TimeoutError, ConnectionError)) or (
            isinstance(error.reason, socket.gaierror) and error.reason.errno == socket.EAI_AGAIN
        )

    return isinstance(error, (TimeoutError, ConnectionError, IncompleteRead))


def fetch_with_retries(
    product: Product, root: Path, opener: OpenerDirector, policy: TransferPolicy
) -> dict[str, str | int]:
    """
    Restarts transiently failed files from fresh private staging with bounded increasing delays.
    """

    for attempt in range(1, policy.attempts + 1):

        try:

            return fetch(product, root, opener, timeout=policy.timeout)

        except (OSError, IncompleteRead) as error:

            if isinstance(error, HTTPError):

                error.close()

            if attempt == policy.attempts or not retryable(error):

                raise

            delay = min(30.0, policy.retry_delay * 2 ** min(attempt - 1, 30))
            print(
                f"Retry {product.relative}: attempt {attempt + 1}/{policy.attempts} "
                f"in {delay:g}s ({type(error).__name__}).",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)

    raise RuntimeError("Transfer attempts exhausted.")


def load_plan(output: Path) -> list[Product]:
    """
    Resumes exactly the recorded product inventory without repeating remote discovery.
    """

    raw: object = json.loads((output / "plan.json").read_text(encoding="utf-8"))

    if not isinstance(raw, list) or not raw:

        raise ValueError("Snapshot plan must contain products.")

    products = []

    for item in raw:

        if (
            not isinstance(item, dict)
            or set(item) != {"url", "relative"}
            or not isinstance(item["url"], str)
            or not isinstance(item["relative"], str)
        ):

            raise ValueError("Invalid snapshot product declaration.")

        product = Product(item["url"], item["relative"])
        product_target(product, output / "Data")
        products.append(product)

    if len({product.relative for product in products}) != len(products):

        raise ValueError("Snapshot plan contains duplicate destinations.")

    return products


def read_inventory(output: Path) -> dict[str, dict[str, str | int]]:
    """
    Reads prior checksums strictly; unrecorded completed transfers are separately revalidated.
    """

    path = output / "downloads.json"

    if not path.exists():

        return {}

    raw: object = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(raw, list):

        raise ValueError("Invalid download inventory.")

    result = {}

    for row in raw:

        if (
            not isinstance(row, dict)
            or set(row) != {"url", "relative", "sha256", "size"}
            or not all(isinstance(row[key], str) for key in ("url", "relative", "sha256"))
            or not isinstance(row["size"], int)
            or isinstance(row["size"], bool)
        ):

            raise ValueError("Invalid download inventory record.")

        if (
            row["size"] <= 0
            or re.fullmatch(r"[a-f0-9]{64}", row["sha256"]) is None
            or row["relative"] in result
        ):

            raise ValueError("Invalid download inventory identity.")

        result[row["relative"]] = row

    return result


def write_inventory(output: Path, records: list[dict[str, str | int]]) -> None:
    """
    Atomically replaces only snapshot-owned transfer metadata after each completed file.
    """

    temporary = output / ".downloads.json.tmp"

    try:

        temporary.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output / "downloads.json")

    finally:

        temporary.unlink(missing_ok=True)


class TransferSession(local):
    """
    Gives each worker independent HTTP handlers and cookies, with shared read-only credentials.
    """

    def __init__(self, manager: HTTPPasswordMgrWithDefaultRealm | None) -> None:
        self.opener = build_opener(HTTPCookieProcessor(CookieJar()))

        if manager is not None:

            self.opener.add_handler(HTTPBasicAuthHandler(manager))


def download_products(
    products: list[Product],
    output: Path,
    manager: HTTPPasswordMgrWithDefaultRealm | None,
    workers: int,
    policy: TransferPolicy = TransferPolicy(),
    resume: bool = False,
) -> None:
    """
    Locks one snapshot and publishes completion only after every planned product validates.
    """

    if len({product.relative for product in products}) != len(products):

        raise ValueError("Download plan contains duplicate destinations.")

    with (output / ".download.lock").open("a") as lock:

        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (output / "SUCCESS").unlink(missing_ok=True)
        transfer_products(products, output, manager, workers, policy, resume)
        (output / "SUCCESS").write_text("All planned GSM files validated.\n", encoding="utf-8")


def transfer_products(
    products: list[Product],
    output: Path,
    manager: HTTPPasswordMgrWithDefaultRealm | None,
    workers: int,
    policy: TransferPolicy,
    resume: bool,
) -> None:
    """
    Records successes as workers finish, retaining independent results even after another fails.
    """

    sessions = TransferSession(manager)
    recorded = read_inventory(output) if resume else {}

    if not recorded.keys() <= {product.relative for product in products}:

        raise ValueError("Download inventory contains products outside the saved plan.")

    completed = recorded.copy()
    failures = []

    def transfer(product: Product) -> dict[str, str | int]:
        """
        Reuses validated destination bytes or transfers one missing monthly product.
        """

        target = product_target(product, output / "Data")

        if resume and target.exists():

            return existing_record(product, target, recorded.get(product.relative))

        record = fetch_with_retries(product, output / "Data", sessions.opener, policy)

        if recorded.get(product.relative, record) != record:

            raise ValueError(
                f"Downloaded product differs from its recorded identity: {product.relative}."
            )

        return record

    with ThreadPoolExecutor(max_workers=workers) as pool:

        futures = {pool.submit(transfer, product): product for product in products}

        for future in as_completed(futures):

            try:

                completed[futures[future].relative] = future.result()

            except (
                OSError,
                ValueError,
                RuntimeError,
                IncompleteRead,
                EOFError,
                zlib.error,
            ) as error:

                failures.append(error)
                print(f"Failed {futures[future].relative}: {error}", file=sys.stderr, flush=True)
                continue

            write_inventory(
                output,
                [completed[item.relative] for item in products if item.relative in completed],
            )
            print(
                f"Validated {futures[future].relative}; "
                f"{len(completed)}/{len(products)} files recorded.",
                flush=True,
            )

    if failures:

        raise RuntimeError(
            f"{len(failures)} product(s) failed; resume snapshot {output}."
        ) from failures[0]


def processing_coverage_end() -> dt.date:
    """
    Reports the common upper coverage bound of pinned date and low-degree tables.
    """

    unused = read_unused_dates()
    limits = [max(unused.index).date()]

    for path in Path(input_cache_dir).glob("TN-*.txt"):

        correction = read_low_degrees(str(path))
        limits.append(max(correction.index.get_level_values("date")))

    return min(limits)


def argument_parser() -> argparse.ArgumentParser:
    """
    Declares fresh-snapshot and explicit-resume options without implicit data replacement.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", type=dt.date.fromisoformat, default=dt.date(2002, 1, 1))
    parser.add_argument("--end-date", type=dt.date.fromisoformat, required=False)
    parser.add_argument("--source", action="append", choices=[source.name for source in sources()])
    parser.add_argument("--limit", type=int, help="Diagnostic maximum files per source.")
    parser.add_argument("--attempts", type=int, default=4, help="Maximum attempts per file.")
    parser.add_argument("--timeout", type=float, default=120, help="Socket timeout in seconds.")
    parser.add_argument(
        "--retry-delay", type=float, default=2, help="Initial retry delay in seconds."
    )
    parser.add_argument(
        "--resume", type=Path, help="Resume an existing snapshot using its saved plan."
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel download sessions.")
    parser.add_argument(
        "--discover-only", action="store_true", help="List files without credentials."
    )
    parser.add_argument("--prompt-credentials", action="store_true")
    parser.add_argument(
        "--output", type=Path, help="Fresh snapshot directory below mission storage."
    )
    return parser


def main() -> None:
    """
    Downloads a fresh or explicitly resumed snapshot and reports its validated data root.
    """

    parser = argument_parser()
    args = parser.parse_args()

    try:

        policy = TransferPolicy(args.attempts, args.timeout, args.retry_delay)

    except ValueError as error:

        parser.error(str(error))

    if args.workers < 1 or (args.limit is not None and args.limit < 1):

        parser.error("Use positive workers and a positive diagnostic limit.")

    if args.resume is not None:

        if any(
            (
                args.output,
                args.discover_only,
                args.source,
                args.limit,
                args.end_date,
                args.start_date != dt.date(2002, 1, 1),
            )
        ):

            parser.error("Resume uses the saved plan; do not pass discovery/output options.")

        output = args.resume

        if not output.resolve().is_relative_to(Path(mission_dir).resolve()):

            parser.error("Download snapshots must remain beneath mission storage.")

        verify_workspace_inputs()
        products = load_plan(output)
        manager = (
            authentication_manager(args.prompt_credentials)
            if any(
                (urlsplit(product.url).hostname or "").endswith(".nasa.gov") for product in products
            )
            else None
        )
        print(f"Resuming snapshot: {output}", flush=True)
        download_products(products, output, manager, args.workers, policy, resume=True)
        print(f"Validated data root: {output / 'Data'}", flush=True)
        return

    if args.end_date is None or args.start_date > args.end_date:

        parser.error("Fresh downloads require --end-date and ordered dates.")

    selected = [source for source in sources() if not args.source or source.name in args.source]
    products = []

    for source in selected:

        found = discover(source, args.start_date, args.end_date)
        print(f"{source.name}: {len(found)} available GSM files", flush=True)
        products.extend(found[: args.limit])

    if args.discover_only:

        print(json.dumps([asdict(product) for product in products], indent=2))
        return

    verify_workspace_inputs()
    coverage_end = processing_coverage_end()
    print(f"Pinned processing tables cover through {coverage_end:%Y-%m}.", flush=True)

    if (args.end_date.year, args.end_date.month) > (coverage_end.year, coverage_end.month):

        print(
            "Later raw months require reviewed correction/date updates before processing.",
            flush=True,
        )

    manager = (
        authentication_manager(args.prompt_credentials)
        if any(source.centre != "ITSG" for source in selected)
        else None
    )
    timestamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or Path(mission_dir) / "monthly_downloads" / timestamp

    if not output.resolve().is_relative_to(Path(mission_dir).resolve()):

        parser.error("Download snapshots must remain beneath mission storage.")

    output.mkdir(parents=True, exist_ok=False)
    print(f"Snapshot: {output}", flush=True)
    options = {
        key: str(value) if isinstance(value, (Path, dt.date)) else value
        for key, value in vars(args).items()
    }
    (output / "options.json").write_text(json.dumps(options, indent=2) + "\n", encoding="utf-8")
    (output / "plan.json").write_text(
        json.dumps([asdict(product) for product in products], indent=2) + "\n", encoding="utf-8"
    )

    download_products(products, output, manager, args.workers, policy)
    print(f"Validated data root: {output / 'Data'}", flush=True)
    print("Protect this snapshot with scripts/protect_monthly_solutions.sh before processing.")


if __name__ == "__main__":

    main()
