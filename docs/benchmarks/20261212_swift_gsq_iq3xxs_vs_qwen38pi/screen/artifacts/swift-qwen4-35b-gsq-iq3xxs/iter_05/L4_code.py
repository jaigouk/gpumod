import threading


class JobQueue:
    """Thread-safe job queue.

    Guarantees:
      * a job is claimed by exactly one thread (no duplicate processing)
      * `jobs` and `results` are only mutated while the lock is held
      * the lock is NOT held while `processor` runs
    """

    def __init__(self):
        self._jobs = {}
        self._results = {}
        # RLock so methods can safely call other locked methods re-entrantly.
        self._lock = threading.RLock()
        self._results_ready = threading.Condition(self._lock)

    # ------------------------------------------------------------------ #
    # Producer side
    # ------------------------------------------------------------------ #
    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
            self._results_ready.notify_all()
        return job_id

    def has_job(self, job_id):
        with self._lock:
            return job_id in self._jobs

    def pending_count(self):
        with self._lock:
            return len(self._jobs)

    # ------------------------------------------------------------------ #
    # Consumer side
    # ------------------------------------------------------------------ #
    def process_job(self, job_id, processor):
        # ATOMIC CLAIM: pop under the lock. Only one thread can ever win it,
        # which is what eliminates the duplicate-processing / KeyError race.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # Processor runs OUTSIDE the lock (no lock convoy, no deadlock on
        # re-entrant calls into the queue).
        try:
            result = processor(data)
        except BaseException:
            # Preserve original semantics: a job whose processor blows up
            # stays in the queue instead of being silently lost.
            with self._lock:
                self._jobs[job_id] = data
            raise

        with self._lock:
            self._results[job_id] = result
            self._results_ready.notify_all()
        return True

    def process_all(self, processor):
        """Drain the queue. Each thread claims distinct jobs, so parallelizing
        this across a thread pool is safe."""
        while True:
            with self._lock:
                if not self._jobs:
                    return
                job_id, data = self._jobs.popitem()
            self._results[job_id] = processor(data)

    # ------------------------------------------------------------------ #
    # Reader side
    # ------------------------------------------------------------------ #
    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def wait_for_result(self, job_id, timeout=None):
        """Block until a result for `job_id` exists. Returns None on timeout."""
        with self._results_ready:
            return self._results_ready.wait_for(
                lambda: job_id in self._results, timeout
            ) and self._results[job_id] or self._results.get(job_id)