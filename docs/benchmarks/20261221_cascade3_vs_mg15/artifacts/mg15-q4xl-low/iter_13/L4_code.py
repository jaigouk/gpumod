import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Single lock protects both dicts. Use RLock if you need
        # re-entrant calls from within processor callbacks.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically check-and-remove: only one thread wins the claim.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock so other threads can add / claim
        # jobs concurrently. The job is already removed, so no
        # other thread can process it again.
        try:
            result = processor(data)
        except Exception:
            # Optional: restore the job on failure so it can be retried
            with self._lock:
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)