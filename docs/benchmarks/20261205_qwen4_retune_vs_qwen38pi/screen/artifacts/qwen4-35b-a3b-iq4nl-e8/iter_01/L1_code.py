import threading
import time
from collections import deque
from typing import Callable, Optional


class JobQueue:
    """Basic FIFO job queue with background processing."""

    def __init__(self, handler: Optional[Callable[[str, dict], dict]] = None) -> None:
        self._jobs: deque[tuple[str, dict]] = deque()
        self._results: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._new_job = threading.Condition(self._lock)
        self._handler = handler or self._default_handler
        self._running = True
        self._worker = threading.Thread(target=self._process_loop, daemon=True)
        self._worker.start()

    @staticmethod
    def _default_handler(job_id: str, data: dict) -> dict:
        return {"job_id": job_id, "status": "completed", "data": data}

    def add_job(self, job_id: str, data: dict) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")
        with self._new_job:
            self._jobs.append((job_id, data))
            self._new_job.notify()
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        with self._lock:
            return self._results.get(job_id)

    def wait_for_result(self, job_id: str, timeout: Optional[float] = None) -> Optional[dict]:
        """Block until the job finishes processing (or timeout elapses)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._lock:
            while job_id not in self._results:
                if deadline is None:
                    self._lock.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._lock.wait(remaining)
            return self._results[job_id]

    def _process_loop(self) -> None:
        while self._running:
            with self._new_job:
                while not self._jobs and self._running:
                    self._new_job.wait()
                if not self._jobs:
                    return
                job_id, data = self._jobs.popleft()
            try:
                result = self._handler(job_id, data)
            except Exception as exc:  # noqa: BLE001
                result = {"job_id": job_id, "status": "failed", "error": str(exc)}
            with self._lock:
                self._results[job_id] = result
                self._lock.notify_all()

    def shutdown(self) -> None:
        """Stop the worker thread once queued jobs are drained."""
        with self._new_job:
            self._running = False
            self._new_job.notify_all()
        self._worker.join()

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs) + len(self._results)


if __name__ == "__main__":
    q = JobQueue(handler=lambda job_id, data: {"job_id": job_id, "sum": sum(data.values())})
    q.add_job("job1", {"task": "process_data", "values": [1, 2, 3]})
    q.add_job("job2", {"task": "other", "values": [4, 5]})
    print(q.wait_for_result("job1", timeout=5))
    print(q.get_result("job2"))
    q.shutdown()