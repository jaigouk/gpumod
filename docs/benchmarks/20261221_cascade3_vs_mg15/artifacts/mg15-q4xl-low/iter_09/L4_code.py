import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Single lock protecting both `jobs` and `results`.
        # A single lock avoids lock-ordering / deadlock issues.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: check + remove in one critical section.
        # Only one thread can successfully pop a given job_id.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process OUTSIDE the lock to allow parallel processing
        # and prevent blocking other threads while work is done.
        try:
            result = processor(data)
        except Exception:
            # Optional: put the job back so it can be retried, or
            # record the failure. Without this, a failed job is lost.
            with self._lock:
                self.jobs[job_id] = data
            raise

        # Publish the result atomically.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)