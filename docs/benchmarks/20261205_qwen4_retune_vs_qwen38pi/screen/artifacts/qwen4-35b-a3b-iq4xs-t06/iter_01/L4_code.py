import threading


class JobQueue:
    """Thread-safe job queue.

    A single lock guards all mutable state. The user-supplied ``processor``
    is always invoked with the lock *released*, so:
      * other jobs can be processed concurrently,
      * a processor that calls back into the queue cannot deadlock.
    """

    def __init__(self):
        # RLock, not Lock: cheap insurance for re-entrant internal calls.
        self._lock = threading.RLock()
        self._jobs = {}          # job_id -> data (queued, not yet claimed)
        self._results = {}       # job_id -> result (completed)
        self._processing = set() # job_ids currently being processed

    # ------------------------------------------------------------------ API

    def add_job(self, job_id, data):
        """Enqueue a job. Atomic with respect to every other operation."""
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        """Process a queued job. Returns True iff *this* caller claimed it.

        Exactly one thread ever gets True for a given job_id.
        """
        # 1. ATOMICALLY CLAIM the job. Removing it from `_jobs` inside the
        #    lock is what makes the check-and-take a single indivisible step.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)
            self._processing.add(job_id)

        # 2. Run user code with NO lock held.
        try:
            result = processor(data)
        except BaseException:
            # Don't leave the job stuck in `_processing` forever.
            with self._lock:
                self._processing.discard(job_id)
            raise

        # 3. Publish the result under the lock.
        with self._lock:
            self._processing.discard(job_id)
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    # ------------------------------------------------------- introspection

    def is_pending(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def is_processing(self, job_id):
        with self._lock:
            return job_id in self._processing

    def pending_jobs(self):
        """Snapshot copy — safe to iterate outside the lock."""
        with self._lock:
            return dict(self._jobs)

    def results_snapshot(self):
        with self._lock:
            return dict(self._results)

    # Read-only aliases for backwards compatibility with `.jobs` / `.results`
    @property
    def jobs(self):
        return self.pending_jobs()

    @property
    def results(self):
        return self.results_snapshot()