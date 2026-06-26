from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]):
        self._jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self._jobs.get(job_id)
        if data is None:
            return False

        delays = [1, 2, 4]
        for attempt in range(4):
            try:
                processor(data)
                data.pop('_retry_count', None)
                data.pop('_retry_delays', None)
                return True
            except Exception:
                data['_retry_delays'] = data.get('_retry_delays', []) + (
                    [delays[attempt]] if attempt < 3 else []
                )
                data['_retry_count'] = attempt + 1
        return False