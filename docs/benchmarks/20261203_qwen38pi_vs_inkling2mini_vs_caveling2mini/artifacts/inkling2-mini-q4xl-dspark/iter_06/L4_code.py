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
        # Atomically claim the job: check AND remove in one critical section.
        # This guarantees no other thread can process the same job.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Run the (potentially slow) processor OUTSIDE the lock,
        # so different jobs can still be processed concurrently.
        try:
            result = processor(data)
        except Exception:
            with self._lock:
                # Restore the job so it can be retried later
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)