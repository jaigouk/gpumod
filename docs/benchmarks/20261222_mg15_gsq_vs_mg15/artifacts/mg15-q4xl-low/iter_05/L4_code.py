import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Single lock protecting both dictionaries.
        # Use RLock if re-entrant access is needed, Lock is sufficient here.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: check existence and remove it
        # under the lock. This ensures only one thread can process
        # a given job_id, even if multiple threads call process_job
        # concurrently for the same job.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock to avoid blocking other threads
        # (add_job, get_result, other process_job calls) while
        # user code runs. The job is already removed, so no other
        # thread can process this same job_id.
        try:
            result = processor(data)
        except Exception:
            # Optional: restore job on failure, or record error
            # Here, we do not store a result; job is considered consumed.
            raise

        # Store result atomically under the lock.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)