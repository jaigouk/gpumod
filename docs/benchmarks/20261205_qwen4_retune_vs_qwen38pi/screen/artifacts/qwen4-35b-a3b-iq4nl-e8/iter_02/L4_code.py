import threading


class JobQueue:
    """
    Thread-safe job queue.

    Invariants:
      1. Every read/write of shared state (self.jobs, self.results) happens
         under self._lock.
      2. A job is *claimed* atomically (popped from self.jobs) by exactly one
         worker, so `processor` is invoked at most once per job_id.

    `processor` is invoked WITHOUT the lock, so independent jobs run in
    parallel and a slow callback cannot block add_job/get_result. The lock is
    an RLock, so a callback may safely re-enter the queue from its own thread.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # --- Critical section 1: atomically claim the job ----------------
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)      # read + remove, atomically

        # --- No lock held: other jobs process concurrently ---------------
        try:
            result = processor(data)
        except BaseException:
            # Preserve original semantics: a failed processor does not
            # consume the job, so it stays eligible for retry.
            with self._lock:
                self.jobs[job_id] = data
            raise

        # --- Critical section 2: publish the result ----------------------
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    # --- Non-breaking helpers -------------------------------------------
    def has_result(self, job_id):
        """`None` is a legal result, so get_result alone is ambiguous."""
        with self._lock:
            return job_id in self.results

    def take_result(self, job_id):
        """Consume a result (bounds memory growth of self.results)."""
        with self._lock:
            return self.results.pop(job_id, None)

    def pending_count(self):
        with self._lock:
            return len(self.jobs)