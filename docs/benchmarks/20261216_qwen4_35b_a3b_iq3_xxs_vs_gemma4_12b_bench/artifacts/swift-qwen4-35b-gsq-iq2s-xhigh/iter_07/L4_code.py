import threading


class JobQueue:
    """Thread-safe job queue.

    Invariant: the lock is held for *all* reads/writes of `jobs` and `results`.
    `processor` is invoked without the lock, so processors must not call back
    into this queue in a way that assumes ordering relative to their own job.
    """

    def __init__(self):
        self.jobs = {}
        self.results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomic claim: exactly one thread gets the data, others get None.
        with self._lock:
            data = self.jobs.pop(job_id, None)
            if data is None:
                return False

        # Do the work outside the lock so independent jobs run concurrently.
        result = processor(data)

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    # --- convenience, also lock-protected ---

    def is_pending(self, job_id):
        with self._lock:
            return job_id in self.jobs

    def clear(self):
        with self._lock:
            self.jobs.clear()
            self.results.clear()