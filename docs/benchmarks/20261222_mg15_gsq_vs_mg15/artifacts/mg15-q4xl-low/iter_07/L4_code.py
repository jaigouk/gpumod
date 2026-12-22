import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # One lock protects both shared dictionaries.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: only one thread can pop it.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock for concurrency.
        # If processor raises, the job is already removed and no
        # partial result is stored; re-raise to the caller.
        result = processor(data)

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)