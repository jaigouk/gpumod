from typing import Callable


class JobQueue:
    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._retry_counts: dict[str, int] = {}

    def add_job(self, job_id: str, data: dict) -> None:
        self._jobs[job_id] = data
        self._retry_counts[job_id] = 0

    def process_job(self, job_id: str, processor: Callable) -> bool:
        if job_id not in self._jobs:
            return False

        data = self._jobs[job_id]
        self._retry_counts[job_id] = 0

        recorded_delays: list[int] = []
        backoff_delays = [1, 2, 4]
        max_attempts = 4

        for attempt in range(max_attempts):
            try:
                processor(data)
            except Exception:
                if attempt < max_attempts - 1:
                    recorded_delays.append(backoff_delays[attempt])
                    data['_delays'] = recorded_delays
                else:
                    recorded_delays.append(backoff_delays[attempt])
                    data['_delays'] = recorded_delays
                    return False
            else:
                if attempt > 0:
                    recorded_delays.append(backoff_delays[attempt - 1])
                    data['_delays'] = recorded_delays
                return True

        return False