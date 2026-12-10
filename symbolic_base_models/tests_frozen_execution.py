"""
Exercises bounded selection and immutable late imports through real isolated subprocesses.
"""

import hashlib
import json
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from symbolic_base_models import execution, frozen_execution, indexed_records, publication
from symbolic_base_models.frozen_execution import dispatch_workers, freeze_sources, worker_command
from symbolic_base_models.indexed_records import read_record, write_records
from symbolic_base_models.publication import write_chunks


def test_index_authentication(tmp_path: Path) -> None:
    """
    Rejects substitution, truncation, invalid indices and changed shared bindings.
    """

    header = write_records(tmp_path / "records", {"policy": "full"}, [{"task": 1}, {"task": 2}])
    assert read_record(header, 2).payload == {"task": 2}

    for index in (0, 3, True):

        with pytest.raises(ValueError):

            read_record(header, index)

    first = header.parent / "00000000000000000001.json"
    second = header.parent / "00000000000000000002.json"
    second.write_bytes(first.read_bytes())

    with pytest.raises(ValueError, match="authentication"):

        read_record(header, 2)

    proof = header.parent / "00000000000000000001.proof"
    proof.write_bytes(proof.read_bytes()[:-1])

    with pytest.raises(ValueError, match="proof length"):

        read_record(header, 1)


def test_selection_has_constant_file_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Reads exactly a fixed header, one selected row and one proof at either inventory size.
    """

    sizes: list[tuple[int, int]] = []
    original = indexed_records.read_bounded

    def observed(path: Path, limit: int) -> bytes:
        """
        Records selected-file byte counts without changing consumption.
        """

        payload = original(path, limit)
        sizes.append((limit, len(payload)))
        return payload

    monkeypatch.setattr(indexed_records, "read_bounded", observed)

    for count in (1, 2000):

        header = write_records(tmp_path / str(count), {}, [{"task": "same"}] * count)
        selected = read_record(header, 1)
        assert selected.count == count

    assert sizes[:3] == sizes[3:]


def test_immutable_late_import_and_damaged_bundle(tmp_path: Path) -> None:
    """
    Executes captured code despite checkout edits, while refusing an altered bundle.
    """

    package = tmp_path / "example"
    package.mkdir()
    (package / "__init__.py").write_text("")
    output = tmp_path / "answer"
    (package / "worker.py").write_text(
        "from pathlib import Path\n"
        "def run(selected):\n"
        "    from .late import VALUE\n"
        "    Path(selected.payload['output']).write_text(VALUE)\n"
    )
    late = package / "late.py"
    late.write_text("VALUE = 'original'\n")
    base = Path(__file__).parent
    repositories = {"base": base, "example": package}
    packages = {
        "symbolic_base_models": base / "symbolic_base_models",
        "example": package,
    }
    bundle = freeze_sources(tmp_path / "code", repositories, packages, ())
    assert bundle == freeze_sources(tmp_path / "code", repositories, packages, ())
    header = write_records(
        tmp_path / "execution",
        {
            "bundle_sha256": bundle.stem.removeprefix("runtime-"),
            "entrypoint": "example.worker:run",
        },
        [{"output": str(output)}],
    )
    late.write_text("VALUE = 'changed'\n")
    result = subprocess.run(
        worker_command(bundle, header, "1"), capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert output.read_text() == "original"
    bundle.write_bytes(bundle.read_bytes() + b"damaged")
    result = subprocess.run(
        worker_command(bundle, header, "1"), capture_output=True, text=True, check=False
    )
    assert result.returncode != 0
    assert "checksum does not match" in result.stderr


def test_missing_owned_module_cannot_fall_back(tmp_path: Path) -> None:
    """
    Refuses newly added checkout modules and wrong execution/bundle associations.
    """

    package = tmp_path / "example"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "worker.py").write_text("def run(selected):\n    from . import newly_added\n")
    base = Path(__file__).parent
    bundle = freeze_sources(
        tmp_path / "code",
        {"base": base, "example": package},
        {"symbolic_base_models": base / "symbolic_base_models", "example": package},
        (),
    )
    (package / "newly_added.py").write_text("VALUE = 1\n")
    header = write_records(
        tmp_path / "execution",
        {
            "bundle_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest(),
            "entrypoint": "example.worker:run",
        },
        [{}],
    )
    result = subprocess.run(
        worker_command(bundle, header, "1"), capture_output=True, text=True, check=False
    )
    assert result.returncode != 0
    assert "absent from the immutable bundle" in result.stderr


def dispatch_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """
    Captures a worker that produces deterministic results and records its active lifetime.
    """

    package = tmp_path / "dispatch_example"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "worker.py").write_text(
        "import fcntl,json,os,time\n"
        "from pathlib import Path\n"
        "assert globals()['__builtins__']['len']([1]) == 1\n"
        "def event(path, state):\n"
        "    with Path(path).open('a') as stream:\n"
        "        fcntl.flock(stream, fcntl.LOCK_EX)\n"
        "        stream.write(json.dumps([state,os.getpid()])+'\\n')\n"
        "        stream.flush()\n"
        "def run(selected):\n"
        "    payload=selected.payload\n"
        "    event(payload['events'],'start')\n"
        "    time.sleep(0.1)\n"
        "    Path(payload['output']).write_text(json.dumps(sum(x*x for x in payload['values'])))\n"
        "    event(payload['events'],'end')\n"
    )
    base = Path(__file__).parent
    bundle = freeze_sources(
        tmp_path / "code",
        {"base": base, "example": package},
        {"symbolic_base_models": base / "symbolic_base_models", "dispatch_example": package},
        (),
    )
    return bundle, package


def dispatch_header(bundle: Path, directory: Path) -> Path:
    """
    Publishes three independent task rows with identical numerical inputs across backends.
    """

    directory.mkdir()
    return write_records(
        directory / "execution",
        {
            "bundle_sha256": bundle.stem.removeprefix("runtime-"),
            "entrypoint": "dispatch_example.worker:run",
        },
        [
            {
                "values": [index, 2, 3],
                "output": str(directory / f"result-{index}.json"),
                "events": str(directory / "events.jsonl"),
            }
            for index in range(1, 4)
        ],
    )


def local_request(backend: str, workers: int) -> execution.ExecutionRequest:
    """
    Supplies explicit local controls without any scheduler environment assumptions.
    """

    return execution.ExecutionRequest(
        backend=backend,
        workers=workers,
        cpus_per_task=1,
        dry_run=False,
        wait=True,
        measure_resources=False,
        batches=None,
        max_running=None,
        account=None,
        partition=None,
        walltime=None,
        memory=None,
        python_module=None,
        export_script=None,
    )


def test_real_serial_and_parallel_subprocess_results_match(tmp_path: Path) -> None:
    """
    Executes the same bundled worker in both local backends and respects their concurrency limits.
    """

    bundle, _ = dispatch_fixture(tmp_path)
    results = []

    for backend, workers in (("serial", 1), ("parallel", 2)):

        directory = tmp_path / backend
        header = dispatch_header(bundle, directory)
        dispatch_workers(bundle, header, 3, local_request(backend, workers), directory / "logs")
        results.append(
            [json.loads((directory / f"result-{index}.json").read_text()) for index in range(1, 4)]
        )
        active: set[int] = set()
        maximum = 0
        seen: set[int] = set()

        for line in (directory / "events.jsonl").read_text().splitlines():

            state, process_id = json.loads(line)

            if state == "start":

                assert process_id not in active
                active.add(process_id)
                seen.add(process_id)
                maximum = max(maximum, len(active))

            else:

                assert state == "end" and process_id in active
                active.remove(process_id)

        assert not active and len(seen) == 3
        assert 1 <= maximum <= workers

    assert results == [[14, 17, 22], [14, 17, 22]]


def test_rendered_scheduler_shares_worker_command_and_global_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Verifies scheduler rendering/submission arguments entirely with mocks and no SLURM contact.
    """

    bundle, _ = dispatch_fixture(tmp_path)
    header = dispatch_header(bundle, tmp_path / "scheduler")
    request = replace(
        local_request("serial", 1),
        backend="slurm",
        max_running=2,
        account="example",
        walltime="00:10:00",
        memory="1G",
    )
    render = Mock(wraps=frozen_execution.render_array)
    submit = Mock(return_value=execution.Submission("123", "", True))
    monkeypatch.setattr(frozen_execution, "render_array", render)
    monkeypatch.setattr(frozen_execution, "submit_array", submit)
    result = dispatch_workers(bundle, header, 3, request, tmp_path / "logs", afterok="122")
    assert result is not None and result.job_id == "123"
    rendered = render.call_args.args
    assert rendered[1] == worker_command(bundle, header, "1")
    assert rendered[2] == len(rendered[1]) - 1
    assert rendered[3].max_running == 2
    submitted = submit.call_args
    assert submitted.args[1] == 3 and submitted.args[2].max_running == 2
    assert submitted.kwargs == {"wait": True, "afterok": "122"}
    assert '"${SLURM_ARRAY_TASK_ID}"' in submitted.args[0]


@pytest.mark.parametrize(
    "versions,error",
    [
        ({"python": "wrong-interpreter"}, "interpreter does not match"),
        ({"python": sys.version, "numpy": "wrong-version"}, "distribution does not match"),
    ],
)
def test_frozen_environment_mismatch_fails_before_callback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, versions: dict[str, str], error: str
) -> None:
    """
    Rejects changed interpreter or numerical distribution identities before scientific execution.
    """

    def supplied_versions(unused_names: tuple[str, ...]) -> dict[str, str]:
        """
        Pins a deliberately incompatible environment in the otherwise valid source bundle.
        """

        return versions

    monkeypatch.setattr(frozen_execution, "distribution_versions", supplied_versions)
    bundle, _ = dispatch_fixture(tmp_path)
    header = dispatch_header(bundle, tmp_path / "wrong-environment")
    result = subprocess.run(
        worker_command(bundle, header, "1"), capture_output=True, text=True, check=False
    )
    assert result.returncode != 0 and error in result.stderr
    assert not (header.parent.parent / "result-1.json").exists()


def test_wrong_bundle_binding_fails_before_callback(tmp_path: Path) -> None:
    """
    Rejects a valid task inventory associated with a different immutable runtime.
    """

    bundle, _ = dispatch_fixture(tmp_path)
    header = write_records(
        tmp_path / "wrong-binding",
        {"bundle_sha256": "0" * 64, "entrypoint": "dispatch_example.worker:run"},
        [{}],
    )
    result = subprocess.run(
        worker_command(bundle, header, "1"), capture_output=True, text=True, check=False
    )
    assert result.returncode != 0
    assert "wrong immutable runtime binding" in result.stderr


@pytest.mark.parametrize("selected", ["header", "row", "proof"])
def test_indexed_files_reject_symlink_substitution(tmp_path: Path, selected: str) -> None:
    """
    Rejects symlink replacements even when their target contains the expected authentic bytes.
    """

    header = write_records(tmp_path / "execution", {}, [{"task": "same"}])
    path = {
        "header": header,
        "row": header.parent / "00000000000000000001.json",
        "proof": header.parent / "00000000000000000001.proof",
    }[selected]
    retained = path.with_suffix(path.suffix + ".retained")
    path.rename(retained)
    path.symlink_to(retained)

    with pytest.raises(OSError):

        read_record(header, 1)


def test_bundle_symlink_rejected_before_execution(tmp_path: Path) -> None:
    """
    Requires a regular bundle file as well as a matching content identity.
    """

    bundle, _ = dispatch_fixture(tmp_path)
    header = dispatch_header(bundle, tmp_path / "symlink-bundle")
    retained = bundle.with_suffix(".retained")
    bundle.rename(retained)
    bundle.symlink_to(retained)
    result = subprocess.run(
        worker_command(bundle, header, "1"), capture_output=True, text=True, check=False
    )
    assert result.returncode != 0
    assert not (header.parent.parent / "result-1.json").exists()


def test_concurrent_identical_bundle_publication(tmp_path: Path) -> None:
    """
    Allows concurrent coordinators to converge on one identical content-addressed bundle.
    """

    package = tmp_path / "example"
    package.mkdir()
    (package / "__init__.py").write_text("")
    base = Path(__file__).parent

    def prepare(unused_index: int) -> Path:
        """
        Publishes the same source identity from independent coordinator threads.
        """

        return freeze_sources(
            tmp_path / "code",
            {"base": base, "example": package},
            {"symbolic_base_models": base / "symbolic_base_models", "example": package},
            (),
        )

    with ThreadPoolExecutor(max_workers=4) as executor:

        bundles = tuple(executor.map(prepare, range(4)))

    assert len(set(bundles)) == 1
    assert hashlib.sha256(bundles[0].read_bytes()).hexdigest() in bundles[0].name
    assert not tuple((tmp_path / "code").glob("*.pending"))


def test_interrupted_inventory_has_no_published_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Keeps partially prepared rows unavailable when a proof publication fails.
    """

    original = indexed_records.durable_write

    def fail_proof(path: Path, payload: bytes) -> None:
        """
        Fails during preparation before the inventory's commit record exists.
        """

        if path.suffix == ".proof":

            raise OSError("Injected proof publication failure.")

        original(path, payload)

    monkeypatch.setattr(indexed_records, "durable_write", fail_proof)

    with pytest.raises(OSError, match="proof publication"):

        write_records(tmp_path / "interrupted", {}, [{"task": 1}])

    assert not tuple((tmp_path / "interrupted").glob("header-*.json"))


def test_stream_publication_failure_has_no_product_or_receipt(tmp_path: Path) -> None:
    """
    Removes partial staging bytes after an interrupted producer.
    """

    def interrupted() -> Iterator[bytes]:
        """
        Simulates a failure after emitting the first part of a payload.
        """

        yield b"first part"
        raise OSError("Injected serialization failure.")

    destination = tmp_path / "result.bin"

    with pytest.raises(OSError, match="serialization failure"):

        write_chunks(destination, interrupted())

    assert not destination.exists()
    assert not tuple(tmp_path.glob("*.pending"))


def test_stream_publication_link_failure_cleans_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Publishes no destination when the atomic link operation fails.
    """

    def failed_link(unused_source: Path, unused_destination: Path) -> None:
        """
        Injects an atomic-publication failure without touching unrelated files.
        """

        raise OSError("Injected link failure.")

    monkeypatch.setattr(publication.os, "link", failed_link)

    with pytest.raises(OSError, match="link failure"):

        write_chunks(tmp_path / "result.bin", [b"complete bytes"])

    assert not tuple(tmp_path.iterdir())


def test_stream_concurrent_publishers_accept_one_exact_product(tmp_path: Path) -> None:
    """
    Preserves a single winner and binds its receipt to its exact streamed bytes.
    """

    destination = tmp_path / "result.bin"

    def publish(index: int) -> publication.ByteReceipt | None:
        """
        Attempts one immutable publication without replacing another publisher.
        """

        try:

            return write_chunks(destination, [f"payload-{index}".encode()])

        except FileExistsError:

            return None

    with ThreadPoolExecutor(max_workers=4) as executor:

        receipts = tuple(value for value in executor.map(publish, range(8)) if value is not None)

    assert len(receipts) == 1
    receipt = receipts[0]
    payload = destination.read_bytes()
    assert receipt.sha256 == hashlib.sha256(payload).hexdigest()
    assert receipt.size_bytes == len(payload)
    assert not tuple(tmp_path.glob("*.pending"))
