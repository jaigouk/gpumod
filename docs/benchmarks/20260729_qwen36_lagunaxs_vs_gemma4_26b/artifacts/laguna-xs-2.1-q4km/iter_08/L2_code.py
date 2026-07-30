from typing import Callable

class JobQueue:
    def __init__(self):
        self.jobs = {}
    
    def add_job(self, job_id: str, data: dict) -> None:
        self.jobs[job_id] = {'data': data, 'recorded_delays': []}
    
    def process_job(self, job_id: str, processor: Callable) -> bool:
        job_entry = self.jobs.get(job_id)
        if not job_entry:
            return False
        data = job_entry['data']
        delays_needed = [1, 2, 4]
        max_attempts = 4
        
        for attempt in range(1, max_attempts + 1):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts:
                    delay = delays_needed[attempt - 1]
                    job_entry['recorded_delays'].append(delay)
        return False