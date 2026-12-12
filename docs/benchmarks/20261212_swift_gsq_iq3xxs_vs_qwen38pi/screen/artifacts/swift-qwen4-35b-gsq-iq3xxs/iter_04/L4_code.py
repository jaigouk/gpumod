import threading


class JobQueue:
    """Thread-safe job queue.

    Invariants, maintained under `self._lock`:
      * a job_id lives in `jobs` (pending) or `results` (done), never both
      * at most one thread ever runs a given job_id
    """

    _MISSING = object()  # sentinel: distinguish "absent" from a legitimate None value

    def __init__(self):
        # RLock: reentrant, so worker code can safely call back into the queue
        self._lock = threading.RLock()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # --- 1. Atomically claim the job -------------------------------
        # pop() is a single dict operation: exactly one thread gets the
        # data, everyone else sees _MISSING and returns False. No TOCTOU.
        with self._lock:
            data = self.jobs.pop(job_id, self._MISSING)
            if data is self._MISSING:
                return False

        # --- 2. Run user code WITHOUT holding the lock -----------------
        # processor() may be slow, and may call add_job/get_result. Holding
        # the lock here would serialize all workers and risk deadlock.
        try:
            result = processor(data)
        except BaseException:
            # Don't silently lose the job; put it back and re-raise.
            with self._lock:
                self.jobs.setdefault(job_id, data)
            raise

        # --- 3. Publish the result under the lock ----------------------
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    def is_pending(self, job_id):
        with self._lock:
            return job_id in self.jobs

    def snapshot(self):
        """Consistent copy of both dicts (never leaks internal references)."""
        with self._lock:
            return dict(self.jobs), dict(self.results)