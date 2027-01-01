"""Run the extraction of several classes at the same time."""
import contextlib
import os
import sys
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

DEFAULT_REQUESTS = 4


def max_requests() -> int:
    """How many classes of one extraction are processed at the same time."""
    try:
        return max(1, int(os.environ.get("ENGINE_PARALLEL_REQUESTS", DEFAULT_REQUESTS)))
    except ValueError:
        return DEFAULT_REQUESTS


class _WholeLines:
    """Standard output for threads: lines of different classes never mix.

    The server reads the TRACE events from here, one per line.
    """

    def __init__(self, stream):
        self._stream = stream
        self._lock = threading.Lock()
        self._pending = threading.local()

    def write(self, text):
        lines, newline, rest = (getattr(self._pending, "text", "") + text).rpartition("\n")
        self._pending.text = rest
        if newline:
            with self._lock:
                self._stream.write(lines + newline)
                self._stream.flush()
        return len(text)

    def flush(self):
        with self._lock:
            self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def run_by_dependency(names, work, depends_on=None):
    """Call work(name) for every name, each one as soon as what it needs is done.

    depends_on maps a name to the one it needs; a dependency that is not in
    names is already available. An error stops the classes not started yet and
    is raised here, including ModelError, which is a SystemExit.
    """
    names = list(names)
    waiting = {
        name: parent
        for name, parent in (depends_on or {}).items()
        if name in names and parent in names and parent != name
    }
    with contextlib.redirect_stdout(_WholeLines(sys.stdout)):
        pool = ThreadPoolExecutor(max_requests())
        try:
            running = {pool.submit(work, name): name for name in names if name not in waiting}
            while running:
                finished, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in finished:
                    done = running.pop(future)
                    future.result()
                    for name in [n for n, parent in waiting.items() if parent == done]:
                        del waiting[name]
                        running[pool.submit(work, name)] = name
            # Classes that wait for each other have no right order
            for name in waiting:
                work(name)
        finally:
            pool.shutdown(cancel_futures=True)


def in_order(results, names):
    """results with the keys in the order of names, as if run one by one."""
    return {
        **{name: results[name] for name in names if name in results},
        **{name: value for name, value in results.items() if name not in names},
    }
