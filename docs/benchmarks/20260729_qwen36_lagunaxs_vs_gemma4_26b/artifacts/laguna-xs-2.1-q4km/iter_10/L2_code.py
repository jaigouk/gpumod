class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.backoff_delays = {}

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data

    def process_job(self, job_id: str, processor) -> bool:
        data = self.jobs[job_id]
        for attempt in range(4):
            try:
                processor(data)
                return True
            except:
                if attempt < 3:
                    delay = 2 ** attempt
                    self.backoff_delays.setdefault(job_id, []).append(delay)
        return False