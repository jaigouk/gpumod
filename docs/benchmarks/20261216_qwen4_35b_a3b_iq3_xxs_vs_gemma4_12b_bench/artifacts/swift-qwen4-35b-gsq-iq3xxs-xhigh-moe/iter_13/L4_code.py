import threading


class JobQueue:
    """Thread-safe job queue.

    State mutations are guarded by a single lock. The (potentially slow)
    `processor` callback runs OUTSIDE the lock, so:
      * threads are not serialized behind a slow user callback, and
      * a processor that re-enters the queue does not deadlock.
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
        # Claim the job: pop is atomic under the lock, so exactly one
        # thread wins for any given job_id. Losers see it as "unknown".
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        try:
            result = processor(data)          # no lock held here
        except Exception:
            # Restore so the job can be retried, and propagate the error.
            with self._lock:
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)