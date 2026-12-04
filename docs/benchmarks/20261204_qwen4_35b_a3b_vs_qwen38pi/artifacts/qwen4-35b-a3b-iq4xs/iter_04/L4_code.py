import threading


class JobQueue:
    """Thread-safe job queue.

    Guarantees:
      * Every method may be called concurrently from any number of threads.
      * Each job_id is claimed by exactly one thread, so `processor` runs
        at most once per job: no double processing, no KeyError.
      * Results are published under the same lock that guards the internal
        bookkeeping, so readers never see an inconsistent state.
    """

    def __init__(self):
        self._jobs = {}
        self._results = {}
        # RLock (reentrant) so a `processor` may safely call back into the
        # queue (add_job / get_result) from inside itself without deadlocking.
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ write
    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    # ------------------------------------------------------------------- read
    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def pop_result(self, job_id):
        with self._lock:
            return self._results.pop(job_id, None)

    def has_job(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending_count(self):
        with self._lock:
            return len(self._jobs)

    # -------------------------------------------------------------- process
    def process_job(self, job_id, processor):
        """Claim and run `job_id`. Returns False if the job is unknown/already claimed.

        The job is removed from the queue at claim time. If `processor` raises,
        the exception propagates and the job is NOT automatically re-queued.
        """
        # ---- CRITICAL SECTION 1: atomically claim the job -----------------
        # `pop` inside the lock collapses "is it there?" + "take it" into a
        # single indivisible step, so exactly one thread can ever win it.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # ---- The lock is deliberately NOT held here ----------------------
        # Running arbitrary user code under the lock would (a) serialize every
        # worker and (b) deadlock if `processor` re-enters the queue or blocks.
        result = processor(data)

        # ---- CRITICAL SECTION 2: publish the result ----------------------
        with self._lock:
            self._results[job_id] = result

        return True