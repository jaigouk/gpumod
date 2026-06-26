from typing import Callable, Dict, Any

class JobQueue:
    def __init__(self):
        self.jobs: Dict[str, Dict[str, Any]] = {}

    def add_job(self, job_id: str, data: Dict[str, Any]) -> None:
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable[[Dict[str, Any]], None]) -> bool:
        data = self.jobs.get(job_id)
        if data is None:
            return False

        if 'retry_count' not in data:
            data['retry_count'] = 0

        for attempt in range(4):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < 3:
                    data['retry_count'] = attempt + 1
                    data['next_delay'] = 2 ** attempt
                else:
                    return False
        return False