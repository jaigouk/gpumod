import threading


class JobQueue:
    """Thread-safe FIFO-ish job queue keyed by job_id."""

    def __init__(self):
        self._jobs = {}
        self._results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically "claim" the job: the same key cannot be claimed twice.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # Run user code outside the lock so slow processors don't block
        # other threads from adding/fetching.
        try:
            result = processor(data)
        except BaseException:
            # Preserve the original behaviour: a failed processor leaves the
            # job queued, so it can be retried.
            with self._lock:
                self._jobs[job_id] = data
            raise

        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)