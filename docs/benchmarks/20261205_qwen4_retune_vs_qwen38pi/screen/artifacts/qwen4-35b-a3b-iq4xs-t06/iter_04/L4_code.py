import threading


class JobQueue:
    """A thread-safe job queue.

    All access to the internal state is guarded by a single lock.  The
    user-supplied `processor` callback is never invoked while the lock is
    held, so jobs can still be processed concurrently.
    """

    def __init__(self):
        self.jobs = {}      # treat as private: only touch via the lock
        self.results = {}   # treat as private: only touch via the lock
        # RLock so public methods may safely call other public methods.
        self._lock = threading.RLock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # --- Critical section 1: atomically CLAIM the job. ---------------
        # The check and the removal happen in one atomic step, so exactly
        # one thread can ever win a given job_id.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)   # claim: removes it in the same step

        # --- Outside the lock: run slow user code. ------------------------
        try:
            result = processor(data)
        except Exception:
            # Claimed but failed: put it back so it can be retried rather
            # than vanishing.  (Re-raise so the caller knows it failed.)
            with self._lock:
                self.jobs[job_id] = data
            raise

        # --- Critical section 2: publish the result. ----------------------
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    # --- Optional helpers (also lock-protected) ---------------------------
    def has_job(self, job_id):
        with self._lock:
            return job_id in self.jobs

    def pending_count(self):
        with self._lock:
            return len(self.jobs)

    def result_count(self):
        with self._lock:
            return len(self.results)