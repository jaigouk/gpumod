import threading
import uuid
from dataclasses import dataclass, field
from typing import Optional, Dict, List
from queue import Queue


@dataclass
class Job:
    job_id: str
    data: dict
    result: Optional[dict] = None


class JobQueue:
    def __init__(self):
        self._queue = Queue()
        self._results: Dict[str, dict] = {}
        # Protect access to _results from concurrent modification
        self._lock = threading.Lock()

    def add_job(self, job_id: str, data: dict) -> str:
        """Add a job to the queue and return the job_id."""
        self._queue.put((job_id, data))
        return job_id

    def get_result(self, job_id: str) -> Optional[dict]:
        """Get the result of a completed job."""
        with self._lock:
            return self._results.get(job_id)

    def set_result(self, job_id: str, result: dict):
        """Set the result for a completed job (called by worker)."""
        with self._lock:
            self._results[job_id] = result

    def get_next_job(self) -> Optional[tuple[str, dict]]:
        """Get the next job from the queue in FIFO order."""
        try:
            return self._queue.get_nowait()
        except Exception:
            return None

    def is_empty(self) -> bool:
        """Check if the queue is empty."""
        return self._queue.empty()