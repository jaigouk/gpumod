import threading


class JobQueue:
    """A thread-safe job queue.

    Every read/write of the internal ``_jobs`` / ``_results`` mappings is
    guarded by a single lock.  The user-supplied ``processor`` is always
    invoked *outside* the lock, so slow processors do not serialise the
    queue and a processor that calls back into the queue cannot deadlock.
    """

    def __init__(self):
        # RLock so that internal helpers may be called from already-locked
        # methods without self-deadlock.
        self._lock = threading.RLock()
        self._jobs = {}
        self._results = {}

    # ---- public API ---------------------------------------------------

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        """Run the processor for ``job_id`` exactly once.

        Returns True if this caller claimed and processed the job,
        False if the job was unknown or already claimed by another thread.
        """
        claimed, data = self._claim_job(job_id)
        if not claimed:
            return False

        # Outside the lock: arbitrary user code must not block the queue.
        try:
            result = processor(data)
        except BaseException:
            # Preserve the original semantics: a failing processor leaves the
            # job pending so it can be retried.  setdefault-style restore so we
            # never clobber a job that another thread re-added meanwhile.
            with self._lock:
                self._jobs.setdefault(job_id, data)
            raise

        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def has_pending(self, job_id):
        with self._lock:
            return job_id in self._jobs

    # ---- read-only snapshots (instead of exposing raw dicts) ---------

    @property
    def pending_jobs(self):
        with self._lock:
            return dict(self._jobs)

    @property
    def results(self):
        with self._lock:
            return dict(self._results)

    # ---- internals ----------------------------------------------------

    def _claim_job(self, job_id):
        """Atomically take ownership of a pending job.

        ``dict.pop`` under the lock makes check-and-remove a single step, so
        at most one thread can ever win a given ``job_id``.
        """
        with self._lock:
            try:
                data = self._jobs.pop(job_id)
            except KeyError:
                return False, None
            return True, data