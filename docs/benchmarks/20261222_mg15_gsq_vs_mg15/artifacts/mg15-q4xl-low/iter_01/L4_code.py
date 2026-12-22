import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Single lock protecting both dictionaries.
        # Use RLock if processor callbacks might re-enter the queue.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: check existence and remove it
        # under the lock. This prevents two threads from processing
        # the same job_id concurrently.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock to avoid blocking other threads
        # while doing potentially long-running work.
        try:
            result = processor(data)
        except Exception:
            # Restore the job on failure so it can be retried,
            # unless it was re-added in the meantime.
            with self._lock:
                self.jobs.setdefault(job_id, data)
            raise

        # Write result atomically under the lock.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)