import threading


class JobQueue:
    """A thread-safe job queue.

    Invariants (all guarded by ``self._lock``):
      * ``_jobs`` contains only *pending* jobs; a job is removed the moment
        a worker claims it, so it can never be claimed twice.
      * ``_results`` is only mutated while the lock is held.
      * User-supplied ``processor`` callables are NEVER invoked while the
        lock is held (no serialization, no deadlock on re-entrant calls).
    """

    _MISSING = object()  # sentinel: distinguishes "absent" from a None value

    def __init__(self):
        self._jobs = {}
        self._results = {}
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- enqueue

    def add_job(self, job_id, data):
        """Enqueue ``data`` under ``job_id``. Returns ``job_id``."""
        with self._lock:
            if job_id in self._jobs or job_id in self._results:
                raise ValueError(f"job {job_id!r} already exists")
            self._jobs[job_id] = data
        return job_id

    # --------------------------------------------------------------- process

    def process_job(self, job_id, processor):
        """Claim and process ``job_id``.

        Returns True if *this* thread claimed and processed the job.
        Returns False if the job was unknown or already claimed elsewhere.
        Exceptions from ``processor`` propagate to the caller; the job stays
        consumed (no silent double-processing on retry).
        """
        # --- Critical section 1: atomically claim the job -----------------
        with self._lock:
            data = self._jobs.pop(job_id, self._MISSING)
            if data is self._MISSING:
                return False          # not pending, or another worker won it

        # --- Lock is NOT held here ----------------------------------------
        # This is the slow, untrusted part. Holding the lock across it would
        # serialize every worker and deadlock if the callback touches the queue.
        result = processor(data)

        # --- Critical section 2: publish the result -----------------------
        with self._lock:
            self._results[job_id] = result
        return True

    # ------------------------------------------------------------------ reads

    def get_result(self, job_id, default=None):
        with self._lock:
            return self._results.get(job_id, default)

    def has_result(self, job_id):
        with self._lock:
            return job_id in self._results

    def is_pending(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending_count(self):
        with self._lock:
            return len(self._jobs)

    def snapshot(self):
        """Consistent view of internal state (never a torn read)."""
        with self._lock:
            return dict(self._jobs), dict(self._results)