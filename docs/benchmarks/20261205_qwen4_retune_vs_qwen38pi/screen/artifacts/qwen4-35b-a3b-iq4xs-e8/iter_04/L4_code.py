import threading


class JobQueue:
    """A thread-safe job queue.

    All access to internal state is guarded by ``self._lock``.  The user
    supplied ``processor`` callable is *never* invoked while the lock is
    held, so long-running jobs do not block other threads and a processor
    that calls back into the queue cannot self-deadlock.
    """

    _MISSING = object()  # sentinel: None is a legitimate result value

    def __init__(self):
        # RLock (re-entrant) so a processor may safely call back into the
        # queue from the same thread; swap for Lock if you prefer strictness.
        self._lock = threading.RLock()
        self.jobs = {}
        self.results = {}

    # ------------------------------------------------------------------ API

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        """Claim and process ``job_id``.

        Returns True if this call actually processed the job, False if the
        job was unknown or had already been claimed by another thread.
        """
        # --- Critical section 1: atomically claim the job -----------------
        with self._lock:
            data = self.jobs.pop(job_id, self._MISSING)
            if data is self._MISSING:
                return False
            # From this point on we exclusively own this job. No other
            # thread can process it, and the delete-then-KeyError race is
            # structurally impossible because `pop` *is* the check.

        # --- Outside the lock: no shared state is touched here -----------
        result = processor(data)

        # --- Critical section 2: publish the result -----------------------
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    # --------------------------------------------------- optional helpers

    def claim_next(self):
        """Atomically pop and return the next (job_id, data) pair, or None.

        Lets you build a worker pool without any extra coordination.
        """
        with self._lock:
            if not self.jobs:
                return None
            job_id, data = next(iter(self.jobs.items()))
            del self.jobs[job_id]
        return job_id, data

    def pending_count(self):
        with self._lock:
            return len(self.jobs)