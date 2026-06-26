from collections import defaultdict
from typing import Callable, Dict, List, Any, Optional


class JobQueue:
    def __init__(self) -> None:
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._history: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self._jobs[job_id] = {
            'data': data,
            'retry_count': 0,
            'delays': [],
            'status': 'pending',
        }

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"Job '{job_id}' not found in queue")

        job = self._jobs[job_id]
        data = job['data']
        max_attempts = 4
        backoff_delays = [1, 2, 4]  # seconds, for retry 1, 2, 3

        for attempt in range(max_attempts):
            if attempt > 0:
                delay = backoff_delays[attempt - 1]
                job['delays'].append(delay)

            try:
                processor(data)
                job['status'] = 'completed'
                return True
            except Exception:
                if attempt == max_attempts - 1:
                    job['status'] = 'failed'
                    return False
                job['retry_count'] += 1

        job['status'] = 'failed'
        return False