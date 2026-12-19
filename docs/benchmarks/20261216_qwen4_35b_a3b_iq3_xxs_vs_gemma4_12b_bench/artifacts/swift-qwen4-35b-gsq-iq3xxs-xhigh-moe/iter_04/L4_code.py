import threading

# Module-private sentinel so a legitimately-None job payload isn't confused
# with "no such job".
_MISSING = object()


class JobQueue:
    """Thread-safe job queue.

    All access to ``jobs`` and ``results`` is guarded by one lock, and jobs are
    *claimed* with ``dict.pop`` so exactly one thread can ever process a job_id.
    """

    def __init__(self):
        # RLock: reentrant, so it's safe if `processor` re-enters the queue
        # (e.g. calls add_job/get_result) without deadlocking.
        self._lock = threading.RLock()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Single atomic step: check + remove. Only one thread gets a non-sentinel.
        with self._lock:
            data = self.jobs.pop(job_id, _MISSING)
            if data is _MISSING:
                return False

        # Run user code WITHOUT holding the lock, so other threads aren't
        # blocked for the duration of a potentially slow processor.
        result = processor(data)

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    # Optional helpers
    def pending(self):
        with self._lock:
            return len(self.jobs)

    def snapshot(self):
        with self._lock:
            return dict(self.results)