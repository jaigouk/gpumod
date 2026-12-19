import threading


class JobQueue:
    """Thread-safe job queue.

    All access to ``jobs`` / ``results`` is serialized by ``_lock``.
    ``process_job`` atomically claims the job under the lock and runs the
    user-supplied ``processor`` *outside* the critical section.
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
        with self._lock:
            # Atomic check-and-claim: exactly one thread can win this race.
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)   # replaces the separate `del`

        # Lock released: processors for different jobs still run in parallel,
        # and a processor that calls back into the queue can't deadlock.
        try:
            result = processor(data)
        except Exception:
            # Preserve original semantics: a failed job stays pending.
            with self._lock:
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    def is_pending(self, job_id):
        with self._lock:
            return job_id in self.jobs