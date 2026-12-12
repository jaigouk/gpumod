import threading
import time


class JobQueue:
    """Thread-safe job queue.

    Invariants:
      * A job_id is removed from `_jobs` (claimed) by exactly one thread.
      * `_jobs` and `_results` are touched only while `_lock` is held.
      * Caller-supplied `processor` code is never invoked while the lock is held.
    """

    def __init__(self):
        self._jobs = {}      # pending: job_id -> data
        self._results = {}   # done:    job_id -> result
        self._lock = threading.RLock()
        # Condition shares the same lock, so notify/wait are mutually exclusive
        # with every mutation below.
        self._cond = threading.Condition(self._lock)

    # ---------------- producer side ----------------

    def add_job(self, job_id, data):
        """Queue a job. Re-adding an id discards any previous result for it."""
        with self._lock:
            self._jobs[job_id] = data
            self._results.pop(job_id, None)
        return job_id

    # ---------------- worker side ----------------

    def process_job(self, job_id, processor):
        """Claim and run one job.

        Returns True if *this* thread ran the job, False if the job is unknown
        or was already claimed/processed by another thread. If `processor`
        raises, the job is put back (eligible for retry) and the exception
        propagates to the caller.
        """
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)   # atomic claim: exactly one winner

        # Lock is NOT held here: slow/user code can't block the queue, can't
        # deadlock against producers, and can safely call back into the queue.
        try:
            result = processor(data)
        except BaseException:
            with self._lock:
                self._jobs.setdefault(job_id, data)  # don't lose the job
                self._cond.notify_all()
            raise

        with self._lock:
            self._results[job_id] = result
            self._cond.notify_all()
        return True

    # ---------------- readers ----------------

    def get_result(self, job_id, default=None):
        """Result for a completed job, or `default`."""
        with self._lock:
            return self._results.get(job_id, default)

    def has_result(self, job_id):
        """True if a result exists — distinguishes a `None` result from 'missing'."""
        with self._lock:
            return job_id in self._results

    def wait_for_result(self, job_id, timeout=None):
        """Block until `job_id` has a result. Returns (found, result)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while job_id not in self._results:
                if deadline is None:
                    self._cond.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False, None
                    self._cond.wait(remaining)
            return True, self._results[job_id]

    @property
    def pending_count(self):
        with self._lock:
            return len(self._jobs)

    def snapshot(self):
        """Consistent copies of pending jobs and completed results."""
        with self._lock:
            return dict(self._jobs), dict(self._results)