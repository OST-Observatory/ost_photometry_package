"""
Multiprocessing Executor for parallel task execution.

Handles multiprocessing using apply_async with support for
exception handling and optional progress bars.
"""

import multiprocessing as mp
from typing import Any

from tqdm import tqdm

from .. import terminal_output

#: Worker pools start their processes with "spawn", whatever the global start
#: method is (the first ``Process`` started, e.g. a plot process, fixes it to
#: "fork" on Linux). A fork from a process with threads (tqdm's monitor, the
#: pool's own handler threads) can leave the new worker waiting forever on a
#: lock another thread held at the fork: seen as a replacement worker
#: (``maxtasksperchild``) stuck flushing stdout and ``Pool.join`` waiting for
#: it with 0 % CPU.
POOL_CONTEXT = mp.get_context("spawn")


def available_memory_bytes() -> int | None:
    """``MemAvailable`` from ``/proc/meminfo``; ``None`` when unknown."""
    try:
        with open("/proc/meminfo") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def workers_for_memory(
    process_num: int | None, bytes_per_worker: float, *, fraction: float = 0.6,
) -> int:
    """Number of workers whose peak memory fits into the available memory.

    ``process_num`` as for :class:`Executor` (``None`` / ``<= 0``: half the
    logical CPUs). At most ``fraction`` of the available memory is planned
    for the workers; at least one worker. Unknown memory: unchanged.
    """
    if process_num is None or process_num <= 0:
        process_num = int(mp.cpu_count() / 2)
    process_num = max(1, process_num)
    available = available_memory_bytes()
    if available is None or bytes_per_worker <= 0:
        return process_num
    return max(1, min(process_num, int(fraction * available // bytes_per_worker)))


#: Plot processes running at the same time. Every plot is a child of the
#: pipeline process (matplotlib, its own copy of the pages it touches:
#: 0.3-0.6 GB); unbounded, the per-epoch calibration plots of 22 frames ran
#: dozens at once and took 13 GB.
MAX_PLOT_PROCESSES = 4
#: Below this available memory a new plot waits for a running one.
PLOT_MIN_AVAILABLE_BYTES = 2 * 1024**3

_plot_processes: list[mp.Process] = []


def _running_plot_processes() -> list[mp.Process]:
    """Drop (and reap) the finished plot processes."""
    alive = []
    for process in _plot_processes:
        if process.is_alive():
            alive.append(process)
        else:
            process.join(timeout=0)
    _plot_processes[:] = alive
    return alive


def _wait_for_plot_slot() -> None:
    from multiprocessing.connection import wait

    while True:
        running = _running_plot_processes()
        if not running:
            return
        if len(running) < MAX_PLOT_PROCESSES:
            available = available_memory_bytes()
            if available is None or available >= PLOT_MIN_AVAILABLE_BYTES:
                return
        wait([p.sentinel for p in running], timeout=5.0)


def start_plot_process(
    target,
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
) -> mp.Process | None:
    """Run a documentary plot without blocking the parent pipeline.

    Starts a child process when the caller is not a daemon; at most
    :data:`MAX_PLOT_PROCESSES` at a time (and none beyond the first while
    less than :data:`PLOT_MIN_AVAILABLE_BYTES` are available): the caller
    waits for a running one to finish. Pool workers
    (``extract_multiprocessing``) are daemons and cannot spawn children, so
    the plot then runs in the current process.
    """
    kwargs = kwargs or {}
    if mp.current_process().daemon:
        target(*args, **kwargs)
        return None
    _wait_for_plot_slot()
    process = mp.Process(target=target, args=args, kwargs=kwargs)
    process.start()
    _plot_processes.append(process)
    return process


class Executor:
    """
    Class that handles the multiprocessing, using apply_async.
    Allows for easy catch of exceptions.

    ``process_num`` of ``None`` or ``<= 0`` uses half the logical CPUs
    (``cpu_count() // 2``).
    """

    def __init__(self, process_num: int | None, **kwargs: Any) -> None:
        if process_num is None or process_num <= 0:
            process_num = int(mp.cpu_count() / 2)

        #   Get max_tasks_per_child parameter
        max_tasks_per_child = kwargs.get("maxtasksperchild", None)
        if max_tasks_per_child is None:
            max_tasks_per_child = 6

        #   Init multiprocessing pool
        self.pool: mp.Pool = POOL_CONTEXT.Pool(
            process_num,
            maxtasksperchild=max_tasks_per_child,
        )
        #   Init variables
        self.res: list[Any] = []
        self.err: Any = None

        #   Add progress bar if requested
        self.progress_bar: tqdm | None = None
        self.add_progress_bar: bool = kwargs.get("add_progress_bar", False)
        n_tasks: int | None = kwargs.get("n_tasks", None)
        if self.add_progress_bar and n_tasks:
            #   one level below the last message, not at the line start
            self.progress_bar = tqdm(
                total=n_tasks,
                bar_format=terminal_output.progress_prefix() + "{l_bar}{bar}{r_bar}",
            )

    def collect_results(self, result: Any) -> None:
        """
        Uses apply_async's callback to set up a separate Queue
        for each process.
        """
        #   Update progress bar
        if isinstance(self.progress_bar, tqdm):
            self.progress_bar.update(1)

        #   Catch all results
        self.res.append(result)

    def callback_error(self, e: BaseException) -> None:
        """
        Handles exceptions by apply_async's error callback.
        """
        terminal_output.print_to_terminal(
            "Exception detected: Try to terminate the multiprocessing Pool",
            style_name="ERROR",
        )
        terminal_output.print_to_terminal(
            f"The exception is: {e}",
            style_name="ERROR",
        )
        #   Terminate pool
        self.pool.terminate()

        #   Terminate progress bar
        if isinstance(self.progress_bar, tqdm):
            self.progress_bar.close()
        self.progress_bar = None

        #   Raise exceptions
        self.err = e
        raise e

    def schedule(
        self,
        function: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> None:
        """
        Call to apply_async.
        """
        if kwargs is None:
            kwargs = {}

        self.pool.apply_async(
            function,
            args,
            kwargs,
            callback=self.collect_results,
            error_callback=self.callback_error,
        )

    def wait(self) -> None:
        """
        Close pool and wait for completion.
        """
        try:
            self.pool.close()
            self.pool.join()
        finally:
            #   Terminate progress bar
            if isinstance(self.progress_bar, tqdm):
                self.progress_bar.close()
            self.progress_bar = None

    def __del__(self) -> None:
        if hasattr(self, "pool") and self.pool:
            self.pool.terminate()
            self.pool.join()
