import threading


class JobQueue:
    """Thread-safe job queue with per-job result storage.

    Guarantees:
      * All public methods may be called concurrently from any number of threads.
      * A job is *claimed* (atomically removed from the pending set) before any
        user code runs, so concurrent calls for the same job_id result in
        exactly one execution. Losers return False.
      * The lock is never held while `processor` executes, so a slow processor
        doesn't block the queue and processors may safely call other methods.
    """

    _MISSING = object()

    def __init__(self):
        self._jobs = {}
        self._results = {}
        # RLock: cheap safety net if future helpers re-enter locked sections.
        self._lock = threading.RLock()

    # ---- producers ------------------------------------------------------
    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    # ---- workers --------------------------------------------------------
    def process_job(self, job_id, processor):
        """Claim and process `job_id`. Returns True iff this call did the work."""
        with self._lock:
            # Atomic claim: check-and-remove happens in ONE critical section,
            # so only one thread can ever win a given job_id.
            data = self._jobs.pop(job_id, self._MISSING)
            if data is self._MISSING:
                return False

        try:
            result = processor(data)      # deliberately OUTSIDE the lock
        except BaseException:
            # The processor blew up. Put the job back so it isn't silently
            # lost, then propagate. Remove this branch if failures should be
            # terminal instead of retried.
            with self._lock:
                self._jobs[job_id] = data
            raise

        with self._lock:
            self._results[job_id] = result
        return True

    # ---- readers --------------------------------------------------------
    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def pending(self):
        with self._lock:
            return list(self._jobs)