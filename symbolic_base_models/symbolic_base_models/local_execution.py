"""
Runs bounded local workers and forwards parent interruption to their owned process groups.
"""

import os
import signal
import subprocess
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager, suppress
from threading import Event, Lock, current_thread, main_thread
from types import FrameType
from typing import NoReturn

__all__ = ["run_commands"]


def terminated(signum: int, unused_frame: FrameType | None) -> NoReturn:
    """
    Unwinds the launcher so its owned workers are stopped before executor shutdown.
    """

    raise SystemExit(128 + signum)


@contextmanager
def termination_handler() -> Iterator[None]:
    """
    Installs SIGTERM cleanup only on the main thread and restores the caller's handler.
    """

    previous = signal.getsignal(signal.SIGTERM)
    main = current_thread() is main_thread()

    if main:

        signal.signal(signal.SIGTERM, terminated)

    try:

        yield

    finally:

        if main and previous is not None:

            signal.signal(signal.SIGTERM, previous)


def stop_workers(processes: tuple[subprocess.Popen[bytes], ...]) -> None:
    """
    Terminates complete owned groups, escalating only for workers that do not finish promptly.
    """

    for process in processes:

        with suppress(ProcessLookupError):

            os.killpg(process.pid, signal.SIGTERM)

    for process in processes:

        try:

            process.wait(timeout=5)

        except subprocess.TimeoutExpired:

            with suppress(ProcessLookupError):

                os.killpg(process.pid, signal.SIGKILL)

            process.wait()


def run_commands(
    commands: Iterable[Sequence[str]], workers: int, environment: Mapping[str, str]
) -> tuple[int, ...]:
    """
    Stops live children and prevents queued launches on Ctrl+C, SIGTERM or dispatch failure.
    """

    if workers < 1:

        raise ValueError("Local concurrency must be positive.")

    active: dict[int, subprocess.Popen[bytes]] = {}
    guard = Lock()
    stopped = Event()

    def launch(command: Sequence[str]) -> int:
        """
        Registers each child before interruption handling can snapshot its owned processes.
        """

        with ExitStack() as resources:

            with guard:

                if stopped.is_set():

                    return 130

                process = resources.enter_context(
                    subprocess.Popen(command, env=environment, start_new_session=True)
                )
                active[process.pid] = process

            try:

                return process.wait()

            finally:

                with guard:

                    active.pop(process.pid, None)

    with termination_handler(), ThreadPoolExecutor(max_workers=workers) as executor:

        try:

            return bounded_results(executor, launch, commands, workers)

        except BaseException:

            with guard:

                stopped.set()
                children = tuple(active.values())

            stop_workers(children)
            raise


def bounded_results(
    executor: ThreadPoolExecutor,
    launch: Callable[[Sequence[str]], int],
    commands: Iterable[Sequence[str]],
    workers: int,
) -> tuple[int, ...]:
    """
    Keeps at most one submitted future per worker while preserving command result order.
    """

    remaining = iter(enumerate(commands))
    pending: dict[Future[int], int] = {}
    results: list[int] = []

    def enqueue() -> bool:
        """
        Consumes another command only when a worker slot is available.
        """

        item = next(remaining, None)

        if item is None:

            return False

        index, command = item
        results.append(0)
        pending[executor.submit(launch, command)] = index
        return True

    for _ in range(workers):

        if not enqueue():

            break

    while pending:

        completed, unused_pending = wait(pending, return_when=FIRST_COMPLETED)

        for future in completed:

            results[pending.pop(future)] = future.result()
            enqueue()

    return tuple(results)
