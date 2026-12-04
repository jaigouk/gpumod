import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically check-and-claim the job (remove it) under the lock.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Run the processor outside the lock so threads don't serialize on it.
        try:
            result = processor(data)
        except Exception:
            # Put the job back so it can be retried, then propagate the error.
            with self._lock:
                self.jobs[job_id] = data
            raise

        # Atomically store the result under the lock.
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)