import threading


class JobQueue:
    """A thread-safe job queue.

    All shared state (``_jobs`` / ``_results``) is guarded by ``_lock``.
    The lock is held only for the short dictionary operations; the caller's
    ``processor`` callback always runs *outside* the critical section so
    that different jobs can be processed concurrently.
    """

    _MISSING = object()  # sentinel, so "no result" is distinct from a None result

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs = {}      # job_id -> pending data
        self._results = {}   # job_id -> result

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # --- critical section: atomically *claim* the job ----------------
        with self._lock:
            if job_id not in self._jobs:
                return False          # never existed, or already claimed
            data = self._jobs.pop(job_id)
        # ------------------------------------------------------------------

        # User code, may block or run for a long time: run it with NO lock
        # held. Because only one thread can pop the job above, exactly one
        # thread ever calls processor() for a given job_id.
        result = processor(data)

        # --- critical section: publish the result ------------------------
        with self._lock:
            self._results[job_id] = result
        # ------------------------------------------------------------------
        return True

    def get_result(self, job_id, default=None):
        with self._lock:
            return self._results.get(job_id, default)

    # --- convenience helpers -------------------------------------------
    def is_pending(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pop_result(self, job_id, default=None):
        """Fetch a result and remove it, atomically."""
        with self._lock:
            return self._results.pop(job_id, default)