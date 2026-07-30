from collections.abc import Callable
class JobQueue:
    def __init__(self):
        self.jobs = {}
    
    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor: Callable[[dict], bool]) -> bool:
        data = self.jobs.get(job_id)
        retries_recorded = []
        
        for attempt in range(4):
            try:
                return processor(data)
            except Exception:
                if attempt < 3:
                    delay = 2 ** attempt
                    retries_recorded.append(delay)
        
        return False