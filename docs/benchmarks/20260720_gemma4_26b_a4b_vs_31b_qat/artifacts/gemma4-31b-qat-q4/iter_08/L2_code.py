from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Any] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        if data is None:
            return False

        backoffs = [1, 2, 4]

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                # Track retry count and record the delay if we are not on the last attempt
                if attempt < 3:
                    delay = backoffs[attempt]
                    data['retry_count'] = attempt + 1
                    data['recorded_delays'] = backoffs[:attempt + 1]
                else:
                    data['retry_count'] = 3
                    data['recorded_delays'] = backoffs

        return False