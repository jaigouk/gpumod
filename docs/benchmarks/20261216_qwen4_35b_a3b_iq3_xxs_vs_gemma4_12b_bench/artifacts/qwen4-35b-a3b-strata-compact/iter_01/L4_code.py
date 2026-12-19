import threading

_MISSING = object()  # sentinel: lets None be valid job data


class JobQueue:
    """Thread-safe job queue.

    The lock guards only the (fast) bookkeeping of ``_jobs`` and ``_results``.
    The user-supplied ``processor`` is deliberately invoked *outside* the lock,
    so jobs genuinely run in parallel instead of being serialized.
    """

    def __init__(self):
        # Use RLock instead if you later need to call a locked method
        # from inside a locked section (e.g. in a subclass).
        self._lock = threading.Lock()
        self._jobs = {}
        self._results = {}

    # ---------- producers ----------

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    # ---------- workers ----------

    def _claim(self, job_id):
        """Atomically remove ``job_id`` from the queue.

        Exactly one caller gets ``(data, True)``; every other caller gets
        ``(None, False)``.  This single operation replaces the racy
        check-then-delete pattern and is what guarantees
        at-most-once processing.
        """
        with self._lock:
            data = self._jobs.pop(job_id, _MISSING)
        if data is _MISSING:
            return None, False
        return data, True

    def process_job(self, job_id, processor):
        data, claimed = self._claim(job_id)
        if not claimed:
            # Unknown, already processed, or in flight on another thread.
            return False

        # --- slow, user-supplied work runs WITHOUT holding the lock ---
        try:
            result = processor(data)
        except BaseException:
            # Don't silently drop a claimed job; put it back for a retry.
            # setdefault() avoids clobbering a newer job re-added meanwhile.
            with self._lock:
                self._jobs.setdefault(job_id, data)
            raise

        with self._lock:
            self._results[job_id] = result
        return True

    # ---------- readers ----------

    def get_result(self, job_id, default=None):
        """The ``default`` arg disambiguates "pending" from "result is None"."""
        with self._lock:
            return self._results.get(job_id, default)

    def has_job(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending_jobs(self):
        with self._lock:
            return len(self._jobs)

    def clear_results(self):
        with self._lock:
            self._results.clear()