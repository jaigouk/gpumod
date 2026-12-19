import threading


class JobQueue:
    def __init__(self):
        self._lock = threading.Lock()   # guards self.jobs and self.results
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Claim the job atomically: only one thread ever gets it.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Processor runs unlocked -> no lock held during potentially long work.
        result = processor(data)

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)