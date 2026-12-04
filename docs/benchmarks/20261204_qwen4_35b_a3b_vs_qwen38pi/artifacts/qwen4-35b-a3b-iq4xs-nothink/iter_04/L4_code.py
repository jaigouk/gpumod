import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self._lock = threading.Lock()  # Protects jobs and results dicts

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        with self._lock:
            if job_id not in self.jobs:
                return False

            # Pop atomically under lock so another thread can't grab the same job
            data = self.jobs.pop(job_id)

        # Run the processor OUTSIDE the lock so we don't block other operations
        result = processor(data)

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)