import threading


class JobQueue:
    """A thread-safe job queue.

    Concurrency rules:
      * every access to shared state (_jobs / _results) happens under _lock
      * no logical operation spans two separate lock acquisitions with
        shared state mutated in between
      * the caller-supplied `processor` is NEVER called while holding the lock,
        so jobs process concurrently and the processor may safely call back
        into the queue
    """

    def __init__(self):
        # RLock (reentrant): internal helpers can acquire without deadlocking.
        self._lock = threading.RLock()
        self._jobs: dict = {}
        self._results: dict = {}

    # ------------------------------------------------------------------ producers

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    # ------------------------------------------------------------------ workers

    def process_job(self, job_id, processor):
        # ATOMIC CLAIM: pop() is a single operation, so at most one thread
        # can ever win this job. This replaces the racy
        #   if job_id not in self.jobs: data = self.jobs[job_id]
        with self._lock:
            try:
                data = self._jobs.pop(job_id)
            except KeyError:
                return False  # missing, or already claimed by another thread

        try:
            result = processor(data)      # <-- runs UNLOCKED (parallelism)
        except BaseException:
            # Preserve the original behaviour: a failing processor leaves the
            # job in the queue so it can be retried.
            with self._lock:
                self._jobs.setdefault(job_id, data)
            raise

        with self._lock:
            self._results[job_id] = result
        return True

    # ------------------------------------------------------------------ consumers

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    # ------------------------------------------------------------------ helpers

    def has_job(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending(self):
        with self._lock:
            return list(self._jobs)

    def all_results(self):
        with self._lock:
            return dict(self._results)