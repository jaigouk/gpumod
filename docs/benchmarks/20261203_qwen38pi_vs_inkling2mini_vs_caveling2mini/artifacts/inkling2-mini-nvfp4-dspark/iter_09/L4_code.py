import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            if job_id in self.jobs or job_id in self.results:
                raise ValueError(f"Job {job_id!r} already exists")
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically check and claim the job. Only ONE thread can win this.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process OUTSIDE the lock so other jobs can run concurrently.
        try:
            result = processor(data)
        except Exception:
            # Restore the job so it can be retried (preserves original semantics)
            with self._lock:
                self.jobs[job_id] = data
            raise

        # Store the result under the lock.
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)