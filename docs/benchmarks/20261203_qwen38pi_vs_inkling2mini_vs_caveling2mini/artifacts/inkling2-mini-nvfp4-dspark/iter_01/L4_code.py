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
        # Atomically check and claim the job (check-and-pop in one critical section).
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)  # remove immediately so no other thread can claim it

        # Process OUTSIDE the lock so multiple jobs run concurrently.
        try:
            result = processor(data)
        except Exception:
            # Restore the job so it can be retried, unless it was re-added
            # or already completed in the meantime.
            with self._lock:
                if job_id not in self.jobs and job_id not in self.results:
                    self.jobs[job_id] = data
            raise

        # Atomically publish the result.
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)