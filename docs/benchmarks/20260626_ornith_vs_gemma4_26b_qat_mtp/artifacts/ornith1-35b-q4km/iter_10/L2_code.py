from typing import Callable, Any

class JobQueue:
    def __init__(self):
        self._jobs: dict[str, dict[str, Any]] = {}

    def add_job(self, job_id: str, data: dict[str, Any]) -> None:
        self._jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False

        data = self._jobs[job_id]
        data['_retry_count'] = data.get('_retry_count', 0)
        delays = [1.0, 2.0, 4.0]

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                data['_retry_count'] += 1
                if attempt < len(delays):
                    data.setdefault('_delays', []).append(delays[attempt])

        return False