import threading


class JobQueue:
    """Thread-safe job queue.

    Invariant: every access to ``_jobs`` / ``_results`` happens while holding
    ``_lock``. The lock is never held across a call to user-supplied code, so
    no external callback can deadlock the queue.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs = {}
        self._results = {}

    # ------------------------------------------------------------------ API

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        """Process ``job_id`` exactly once. Returns False if it was unknown
        or already claimed by another thread."""
        # 1. Atomically CLAIM the job: pop() does the existence check and the
        #    removal in one locked step. No KeyError, no double-processing.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # 2. Run user code OUTSIDE the lock.
        try:
            result = processor(data)
        except BaseException:
            # Preserve original semantics: the job stays queued on failure.
            # setdefault so we don't clobber a newer submission.
            with self._lock:
                self._jobs.setdefault(job_id, data)
            raise

        # 3. Publish the result under the lock, *before* signalling success,
        #    so any caller that sees True is guaranteed to see the result.
        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    # --------------------------------------------- safe read-only helpers

    def has_job(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending_jobs(self):
        """Snapshot copy — safe to iterate without touching the lock again."""
        with self._lock:
            return list(self._jobs.items())

    def clear(self):
        with self._lock:
            self._jobs.clear()
            self._results.clear()