import queue
import threading
from collections import deque
from typing import Callable, Optional


class JobQueue:
    """
    A simple FIFO job queue.

    Jobs are stored internally and processed (in order) by a background
    worker thread. Results are stored keyed by job_id and can be
    retrieved with get_result().
    """

    def __init__(
        self,
        handler: Optional[Callable[[dict], dict]] = None,
        autostart: bool = True,
    ) -> None:
        self._results: dict[str, dict] = {}
        self._job_data: dict[str, dict] = {}
        self._pending: deque[str] = deque()          # FIFO order of pending jobs
        self._ready: "queue.Queue[str]" = queue.Queue()  # handoff to worker
        self._lock = threading.Lock()
        self._handler = handler or self._default_handler

        self._worker = threading.Thread(
            target=self._process_loop, name="JobQueueWorker", daemon=True
        )
        if autostart:
            self._worker.start()

    # --- Public API -----------------------------------------------------

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        with self._lock:
            if job_id in self._job_data:
                raise ValueError(f"Duplicate job_id: {job_id!r}")
            self._job_data[job_id] = data
            self._pending.append(job_id)

        self._ready.put(job_id)
        return job_id

    def get_result(self, job_id: str) -> dict | None:
        """Return the result of a completed job, or None if not done/unknown."""
        with self._lock:
            return self._results.get(job_id)

    def wait(self, timeout: float | None = None) -> None:
        """Block until all currently queued jobs have been processed."""
        self._ready.join()
        if timeout is not None and self._ready.unfinished_tasks:
            raise TimeoutError("Jobs not completed within timeout")

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    # --- Internal -------------------------------------------------------

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "completed", "data": data}

    def _process_loop(self) -> None:
        while True:
            job_id = self._ready.get()  # blocks; FIFO via Queue
            try:
                with self._lock:
                    data = self._job_data[job_id]
                try:
                    result = self._handler(data)
                except Exception as exc:  # noqa: BLE001
                    result = {"status": "failed", "error": str(exc)}

                with self._lock:
                    self._results[job_id] = result
                    if self._pending and self._pending[0] == job_id:
                        self._pending.popleft()
            finally:
                self._ready.task_done()


if __name__ == "__main__":
    def example_handler(data: dict) -> dict:
        value = data.get("value", 0)
        return {"status": "completed", "value": value * 2}

    q = JobQueue(handler=example_handler)

    job_id = q.add_job("job1", {"task": "process_data", "value": 21})
    q.add_job("job2", {"task": "process_more", "value": 5})

    q.wait()

    print(job_id)                # job1
    print(q.get_result("job1"))  # {'status': 'completed', 'value': 42}
    print(q.get_result("job2"))  # {'status': 'completed', 'value': 10}
    print(q.get_result("nope"))  # None