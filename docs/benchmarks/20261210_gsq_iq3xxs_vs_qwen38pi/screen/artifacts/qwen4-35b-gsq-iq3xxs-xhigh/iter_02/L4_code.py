import threading

_MISSING = object()  # sentinel: distinguishes "absent" from a legitimate None value


class JobQueue:
    """Thread-safe job queue.

    Concurrency contract:
      * All access to `jobs` / `results` is serialized by `self._lock`.
      * The user-supplied `processor` is always invoked OUTSIDE the lock, so a
        slow or re-entrant callback can neither block other workers nor deadlock.
      * A job is *claimed* atomically with `pop`. Exactly one thread can win the
        claim, which eliminates the TOCTOU race, prevents duplicate processing,
        and makes the `KeyError` on delete impossible.
    """

    def __init__(self):
        self.jobs = {}
        self.results = {}
        # RLock: a processor may safely call back into the queue from its own
        # thread (add_job / get_result / nested process_job) without deadlocking.
        self._lock = threading.RLock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self._lock:
            # Atomic check-and-remove. Only one caller receives a real value;
            # every other caller gets _MISSING and backs off.
            data = self.jobs.pop(job_id, _MISSING)

        if data is _MISSING:
            return False  # never queued, already processed, or claimed elsewhere

        try:
            result = processor(data)  # runs WITHOUT holding the lock
        except BaseException:
            # Don't silently lose the job on failure (the original left it queued).
            with self._lock:
                self.jobs.setdefault(job_id, data)
            raise

        with self._lock:
            self.results[job_id] = result  # published atomically, after completion
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    # --- convenience helpers, also fully locked ---
    def has_result(self, job_id):
        with self._lock:
            return job_id in self.results

    def pending_ids(self):
        with self._lock:
            return list(self.jobs)   # snapshot, so callers can iterate safely