import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Single lock protects both dicts
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically check for existence AND claim the job by
        # removing it. Only one thread can win this race.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process OUTSIDE the lock. This prevents one slow job
        # from blocking all other add/process/get operations,
        # and the job is already claimed so no duplicate work occurs.
        try:
            result = processor(data)
        except Exception:
            # Optional: restore job on failure, or handle error.
            # Here we propagate the exception after not storing a result.
            raise

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)