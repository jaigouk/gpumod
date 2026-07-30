class JobQueue:

    def __init__(self):
        self.jobs = {}
        self.job_retries = defaultdict(int)
        self.recorded_delays = defaultdict(list)

    def add_job(self, job_id: str, data: dict):
        self.jobs[job_id] = data
        self.job_retries[job_id] = 0
        self.recorded_delays[job_id] = []

    def process_job(self, job_id: str, processor: Callable) -> bool:
        data = self.jobs.get(job_id)
        if data is None:
            return False

        max_attempts = 4
        for attempt in range(max_attempts):
            try:
                processor(data)
                return True
            except Exception:
                if attempt < max_attempts - 1:
                    delay = 2 ** attempt  # delays are 1, 2, 4 for each retry (attempt 0,1,2)
                    self.recorded_delays[job_id].append(delay)
        return False