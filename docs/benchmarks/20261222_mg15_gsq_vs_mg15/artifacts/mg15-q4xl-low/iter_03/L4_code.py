import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Single lock protecting both dicts.
        # Use RLock if you need re-entrant locking in subclasses / callbacks.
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

        # Do the (potentially slow) work OUTSIDE the lock so other
        # threads aren't blocked while processing.
        try:
            result = processor(data)
        except Exception:
            # On failure, optionally restore the job or store the error.
            # Here we re-queue it so it can be retried.
            with self._lock:
                self.jobs[job_id] = data
            raise

        # Store the result atomically under the lock.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)