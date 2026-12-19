import threading

_MISSING = object()  # sentinel: distinguish "absent" from a stored None


class JobQueue:
    """Thread-safe FIFO-ish job queue. A job is processed at most once."""

    def __init__(self):
        self.jobs = {}
        self.results = {}
        self._lock = threading.Lock()  # guards self.jobs and self.results

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomic claim: only one thread gets the data; others get _MISSING.
        with self._lock:
            data = self.jobs.pop(job_id, _MISSING)

        if data is _MISSING:
            return False

        # Lock intentionally released here: processor may be slow or re-enter the queue.
        result = processor(data)

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    def has_job(self, job_id):
        with self._lock:
            return job_id in self.jobs

    def pending(self):
        with self._lock:
            return len(self.jobs)

    def snapshot(self):
        """Consistent view of jobs + results at a single point in time."""
        with self._lock:
            return dict(self.jobs), dict(self.results)