import threading


class JobQueue:
    """Thread-safe job queue.

    Invariants:
      * A job_id lives in either `jobs` (pending) or `results` (done), never both.
      * Exactly one thread ever processes a given job_id.
    """

    def __init__(self):
        self._jobs = {}
        self._results = {}
        # One lock guards both dicts, so they can only change together.
        self._lock = threading.Lock()
        # Condition shares the same lock; used only to wait for results.
        self._done = threading.Condition(self._lock)

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomic claim: pop under the lock, so only one thread can win job_id.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # Run the processor *outside* the lock so slow work doesn't block
        # add_job / other process_job callers.
        try:
            result = processor(data)
        except Exception:
            # Don't silently lose the job; re-queue it and propagate.
            # (Drop this block if you'd rather fail-fast and discard.)
            with self._lock:
                self._jobs[job_id] = data
                self._done.notify_all()
            raise

        with self._lock:
            self._results[job_id] = result
            self._done.notify_all()
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def wait_for_result(self, job_id, timeout=None):
        """Block until a result exists. Returns False on timeout."""
        with self._done:
            return self._done.wait_for(lambda: job_id in self._results, timeout)

    def is_pending(self, job_id):
        with self._lock:
            return job_id in self._jobs