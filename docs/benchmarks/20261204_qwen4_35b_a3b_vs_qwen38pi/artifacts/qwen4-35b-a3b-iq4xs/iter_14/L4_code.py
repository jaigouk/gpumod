import threading


class JobQueue:
    """Thread-safe job queue.

    All mutable state is guarded by ``self._lock``. The processor callback is
    never invoked while the lock is held, so jobs still run concurrently.
    """

    def __init__(self):
        self._jobs = {}      # job_id -> pending data
        self._results = {}   # job_id -> result
        self._errors = {}    # job_id -> exception raised by the processor
        self._lock = threading.Lock()

    # ---------------- producer side ----------------

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    # ---------------- consumer side ----------------

    def claim(self, job_id):
        """Atomically take ownership of a job.

        Returns ``(True, data)`` if this thread won the job, or
        ``(False, None)`` if it never existed or was already claimed.
        This single atomic pop is what guarantees exactly-once processing.
        """
        with self._lock:
            if job_id in self._jobs:
                return True, self._jobs.pop(job_id)
            return False, None

    def process_job(self, job_id, processor):
        """Claim and process a job. Returns True if *this* thread processed it."""
        found, data = self.claim(job_id)
        if not found:
            return False  # another worker already has it, or unknown id

        try:
            result = processor(data)   # runs WITHOUT the lock
        except BaseException as exc:
            with self._lock:
                self._errors[job_id] = exc
            raise

        with self._lock:
            self._results[job_id] = result
        return True

    def process_next(self, processor):
        """Worker-loop helper: process one arbitrary pending job, if any."""
        with self._lock:
            if not self._jobs:
                return None
            job_id, data = self._jobs.popitem()
        processor(data)
        with self._lock:
            pass
        return job_id

    # ---------------- read side ----------------

    def get_result(self, job_id, default=None):
        with self._lock:
            return self._results.get(job_id, default)

    def has_result(self, job_id):
        with self._lock:
            return job_id in self._results

    def get_error(self, job_id):
        with self._lock:
            return self._errors.get(job_id)

    def pending_count(self):
        with self._lock:
            return len(self._jobs)

    def results(self):
        with self._lock:
            return dict(self._results)