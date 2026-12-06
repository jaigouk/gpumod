from __future__ import annotations

import threading
from collections import deque
from typing import Callable, Dict, List, Optional


class JobQueue:
    """A simple FIFO job queue with background worker processing."""

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        workers: int = 1,
        autostart: bool = True,
    ) -> None:
        self._handler = handler or JobQueue.default_handler
        self._worker_count = max(1, workers)

        # FIFO ordering of incoming job ids
        self._queue: deque[str] = deque()
        # job_id -> payload
        self._jobs: Dict[str, dict] = {}
        # job_id -> result (only for finished jobs)
        self._results: Dict[str, dict] = {}
        # job_id -> count of workers currently waiting/running it
        self._in_flight: set[str] = set()

        self._cond = threading.Condition()
        self._workers: List[threading.Thread] = []
        self._running = False

        if autostart:
            self.start()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        with self._cond:
            if job_id in self._jobs:
                raise ValueError(f"Duplicate job_id: {job_id!r}")
            self._jobs[job_id] = dict(data)
            self._queue.append(job_id)
            self._cond.notify()  # wake one worker
            return job_id

    def get_result(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """Return the result of a completed job, or None if not ready/unknown."""
        if job_id not in self._jobs:
            return None

        with self._cond:
            if job_id in self._results:
                return dict(self._results[job_id])
            if timeout is None:
                return None
            self._cond.wait_for(
                lambda: job_id in self._results, timeout=timeout
            )
            return dict(self._results[job_id]) if job_id in self._results else None

    def is_finished(self, job_id: str) -> bool:
        with self._cond:
            return job_id in self._results

    def pending_count(self) -> int:
        with self._cond:
            return len(self._queue)

    def wait_all(self, timeout: Optional[float] = None) -> bool:
        """Block until every queued job has a result. True if all done."""
        with self._cond:
            def done() -> bool:
                return all(j in self._results for j in self._jobs)
            return self._cond.wait_for(done, timeout=timeout)

    # ------------------------------------------------------------------ #
    # Worker management
    # ------------------------------------------------------------------ #
    def start(self) -> None:
        with self._cond:
            if self._running:
                return
            self._running = True
            for i in range(self._worker_count):
                t = threading.Thread(
                    target=self._worker_loop,
                    name=f"jobqueue-worker-{i}",
                    daemon=True,
                )
                self._workers.append(t)
                t.start()

    def stop(self, timeout: Optional[float] = 5.0) -> None:
        with self._cond:
            self._running = False
            self._cond.notify_all()
            workers, self._workers = self._workers, []
        for t in workers:
            t.join(timeout)

    def __enter__(self) -> "JobQueue":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.wait_all(timeout=30.0)
        self.stop()

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue and self._running:
                    self._cond.wait()
                if not self._running and not self._queue:
                    return
                job_id = self._queue.popleft()  # FIFO
                self._in_flight.add(job_id)

            try:
                result = self._run(job_id)
            except Exception as exc:  # noqa: BLE001
                result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

            with self._cond:
                self._in_flight.discard(job_id)
                self._results[job_id] = result
                self._cond.notify_all()

    def _run(self, job_id: str) -> dict:
        data = dict(self._jobs[job_id])
        output = self._handler(data)
        if output is None:
            output = {}
        if not isinstance(output, dict):
            output = {"value": output}
        return {"status": "completed", "job_id": job_id, "result": output}

    @staticmethod
    def default_handler(data: dict) -> dict:
        return dict(data)