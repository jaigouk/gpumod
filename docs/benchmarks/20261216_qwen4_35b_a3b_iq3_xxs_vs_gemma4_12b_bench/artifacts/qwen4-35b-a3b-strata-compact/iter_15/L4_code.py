import threading


class JobQueue:
    """Thread-safe job queue.

    Jobs are *claimed* atomically: exactly one worker can process a given
    job_id, and the (potentially slow) processor runs outside the lock so
    workers actually run concurrently.
    """

    def __init__(self):
        # RLock so internal helpers can be safely called from locked paths.
        self._lock = threading.RLock()
        self._jobs = {}      # job_id -> pending data
        self._results = {}   # job_id -> computed result

    def add_job(self, job_id, data):
        """Enqueue a job. Returns the job_id."""
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        """Claim and run `job_id`. Returns True if this call processed it."""
        # --- critical section 1: atomically claim the job ---
        with self._lock:
            data = self._jobs.pop(job_id, _MISSING)
            if data is _MISSING:
                return False   # already claimed by another worker, or never added

        # --- lock released here: expensive work runs concurrently ---
        try:
            result = processor(data)
        except BaseException:
            # Don't silently lose the job: put it back for retry.
            with self._lock:
                self._jobs[job_id] = data
            raise

        # --- critical section 2: publish the result ---
        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        """Return the result for `job_id`, or None if not available."""
        with self._lock:
            return self._results.get(job_id)

    def has_job(self, job_id):
        """True if `job_id` is still queued (not yet claimed)."""
        with self._lock:
            return job_id in self._jobs

    def pending_count(self):
        with self._lock:
            return len(self._jobs)

    def result_count(self):
        with self._lock:
            return len(self._results)


# Sentinel so we can distinguish "missing" from a job whose data is None.
_MISSING = object()