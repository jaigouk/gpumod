from typing import Any, Callable, Dict, Optional
from collections import defaultdict
import time

class JobQueue:
    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._processor_attempts: Dict[str, int] = defaultdict(int)
        self._wait_times: Dict[str, list] = defaultdict(list)

    def add_job(self, job_id: str, data: Any) -> None:
        self._jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise ValueError(f"Job {job_id} not found")

        if processor_attempts[job_id] >= 4:
            return False

        wait_time = 2 ** (processor_attempts[job_id] - 1)
        self._wait_times[job_id].append(wait_time)

        try:
            processor(self._jobs[job_id])
            return True
        except Exception:
            processor_attempts[job_id] += 1
            return False