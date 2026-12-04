from collections import deque
from threading import Lock
from typing import Any, Callable, Dict, Optional


class JobQueue:
    """A basic FIFO job queue that stores jobs until they are processed."""

    def __init__(self, handler: Optional[Callable[[dict], dict]] = None) -> None:
        self._jobs: deque[str] = deque()
        self._data: Dict[str, dict] = {}
        self._results: Dict[str, dict] = {}
        self._lock = Lock()
        self._handler = handler or self._default_handler

    @staticmethod
    def _default_handler(data: dict) -> dict:
        return {"status": "completed", "data": data}

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return its job_id."""
        with self._lock:
            if job_id in self._data or job_id in self._results:
                raise ValueError(f"Duplicate job_id: {job_id}")
            self._jobs.append(job_id)
            self._data[job_id] = data
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Return the result of a completed job, or None if not finished."""
        with self._lock:
            return self._results.get(job_id)

    def process_next(self) -> Optional[str]:
        """Process the oldest pending job. Returns its job_id or None."""
        with self._lock:
            if not self._jobs:
                return None
            job_id = self._jobs.popleft()
            data = self._data.pop(job_id, {})

        try:
            result = self._handler(data)
        except Exception as exc:  # noqa: BLE001
            result = {"status": "failed", "error": str(exc)}

        with self._lock:
            self._results[job_id] = result
        return job_id

    def process_all(self) -> None:
        """Process every pending job in FIFO order."""
        while True:
            with self._lock:
                if not self._jobs:
                    return
            self.process_next()

    def is_pending(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._data

    def is_done(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._results

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs) + len(self._results)

    def __contains__(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._data or job_id in self._results


if __name__ == "__main__":
    queue = JobQueue()
    job_id = queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email"})
    queue.process_all()
    print(job_id, queue.get_result("job1"))
    print(queue.get_result("job2"), queue.get_result("missing"))