import threading

# Sentinel so a legitimate `None` payload isn't confused with "job not found".
_MISSING = object()


class JobQueue:
    """
    A thread-safe job queue.

    All mutable state (`_jobs`, `_results`) is guarded by `_lock`.
    The invariant maintained by that lock:

        a job_id is either pending in `_jobs` OR completed in `_results`,
        and at most one thread ever owns it.
    """

    def __init__(self):
        # RLock rather than Lock: allows a processor that re-enters the
        # queue (add_job / get_result) without self-deadlocking.
        self._lock = threading.RLock()
        self._jobs = {}
        self._results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # --- Critical section 1: atomically CLAIM the job -----------------
        # pop() under the lock means exactly one thread can ever observe
        # and remove a given job_id. The old check-then-act pair is gone.
        with self._lock:
            data = self._jobs.pop(job_id, _MISSING)

        if data is _MISSING:
            return False            # not queued, or already claimed elsewhere

        # --- Outside the lock: run untrusted/user code --------------------
        # Never call `processor` while holding `_lock`: it would serialise
        # every job and risk deadlock on re-entrant calls.
        try:
            result = processor(data)
        except BaseException:
            # The job was claimed but never completed. Put it back rather
            # than silently dropping it, then let the caller see the error.
            with self._lock:
                self._jobs.setdefault(job_id, data)
            raise

        # --- Critical section 2: publish the result ------------------------
        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def has_job(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def __len__(self):
        with self._lock:
            return len(self._jobs)