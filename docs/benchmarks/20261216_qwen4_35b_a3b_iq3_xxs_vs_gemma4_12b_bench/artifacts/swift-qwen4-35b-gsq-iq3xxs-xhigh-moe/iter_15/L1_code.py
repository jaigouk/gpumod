from collections import deque
from typing import Any, Callable, Deque, Dict, Optional


class JobQueue:
    """Simple FIFO job queue with per-job result storage."""

    def __init__(self) -> None:
        self._pending: Deque[str] = deque()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._results: Dict[str, Dict[str, Any]] = {}

    def add_job(self, job_id: str, data: dict) -> str:
        if job_id in self._jobs:
            raise ValueError(f"duplicate job_id: {job_id}")
        self._jobs[job_id] = dict(data)
        self._pending.append(job_id)
        return job_id

    def get_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self._results.get(job_id)

    def is_pending(self, job_id: str) -> bool:
        return job_id in self._jobs and job_id not in self._results

    def pending_count(self) -> int:
        return len(self._pending)

    def process_next(self, handler: Optional[Callable[[dict], Any]] = None) -> Optional[str]:
        if not self._pending:
            return None
        job_id = self._pending.popleft()
        try:
            output = handler(self._jobs[job_id]) if handler else self._jobs[job_id]
            self._results[job_id] = {"status": "completed", "output": output}
        except Exception as exc:
            self._results[job_id] = {"status": "failed", "error": str(exc)}
        return job_id

    def process_all(self, handler: Optional[Callable[[dict], Any]] = None) -> None:
        while self._pending:
            self.process_next(handler)


if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("job1", {"task": "process_data"})
    queue.add_job("job2", {"task": "send_email"})
    queue.process_next(lambda data: {"done": data["task"]})
    print(queue.get_result("job1"))