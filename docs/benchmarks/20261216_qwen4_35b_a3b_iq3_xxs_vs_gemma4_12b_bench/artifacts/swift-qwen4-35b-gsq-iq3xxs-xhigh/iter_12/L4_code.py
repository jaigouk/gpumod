import threading


class JobQueue:
    """Thread-safe job queue.

    State transitions (add / claim / store) are guarded by a lock.
    The processor callback runs OUTSIDE the lock, so processing is not
    serialized and a callback that touches the queue cannot deadlock.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)      # atomic claim: one winner only

        try:
            result = processor(data)
        except Exception:
            # Preserve original semantics: a failed job stays in the queue.
            with self._lock:
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    def has_job(self, job_id):
        with self._lock:
            return job_id in self.jobs