from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]):
        self._jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            raise KeyError(f"Job '{job_id}' not found in queue.")

        data = self._jobs[job_id]
        # Exponential backoff delays for retries 1, 2, 3
        delays = [1, 2, 4]

        for attempt in range(1, 5):  # 1 initial + 3 retries = 4 attempts
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 4:
                    delay = delays[attempt - 1]
                    data['retry_count'] = attempt
                    data['last_delay'] = delay
                else:
                    data['retry_count'] = 3

        return False