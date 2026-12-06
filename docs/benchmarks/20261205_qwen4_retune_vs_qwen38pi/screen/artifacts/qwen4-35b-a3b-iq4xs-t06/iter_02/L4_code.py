import threading


class JobQueue:
    """A thread-safe job queue.

    Concurrency contract
    --------------------
    * Every access to shared state (`_jobs`, `_results`) happens under
      `self._lock`.
    * A job is *claimed* by atomically popping it from `_jobs`.  Because the
      pop is inside the lock, exactly one thread can ever own a job id.
      This eliminates the check-then-act race and the duplicate `del`.
    * `processor` is invoked OUTSIDE the lock, so slow/blocking work does not
      serialise the queue.  Only two O(1) dict operations are ever contended.
    """

    _MISSING = object()  # sentinel: distinguishes "absent" from a stored None

    def __init__(self):
        self._jobs = {}
        self._results = {}
        # RLock, not Lock: safe if a subclass or future method calls another
        # public method while already holding the lock.
        self._lock = threading.RLock()

    # ---------------- producer side ----------------

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    # ---------------- worker side ----------------

    def process_job(self, job_id, processor):
        # 1. Atomic claim.  Only one thread can win this pop.
        with self._lock:
            data = self._jobs.pop(job_id, self._MISSING)
            if data is self._MISSING:
                return False  # unknown, already claimed, or already processed

        # 2. Run user code WITHOUT the lock held.
        try:
            result = processor(data)
        except Exception:
            # Claiming removed the job before we knew processing would fail.
            # Put it back so a failure doesn't silently lose the job.
            # (Note: this means a permanently-failing job will be retried
            # forever — add a retry counter if that's a concern.)
            with self._lock:
                self._jobs[job_id] = data
            raise

        # 3. Publish the result under the lock.
        with self._lock:
            self._results[job_id] = result
        return True

    # ---------------- consumer side ----------------

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    # ---------------- helpers ----------------

    def has_job(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending_count(self):
        with self._lock:
            return len(self._jobs)

    def clear(self):
        with self._lock:
            self._jobs.clear()
            self._results.clear()