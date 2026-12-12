import threading


class JobQueue:
    """A thread-safe job queue.

    All access to ``jobs`` and ``results`` is guarded by ``self._lock``.
    The lock is never held while a user-supplied ``processor`` runs, so
    different jobs may be processed in parallel and a processor may safely
    call back into the queue without deadlocking.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomic claim: pop inside the lock, so exactly one thread wins.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Lock released -> processors run concurrently.
        try:
            result = processor(data)
        except BaseException:
            # Don't silently drop the job if the processor failed; put it
            # back and let the caller decide about retries.
            with self._lock:
                self.jobs[job_id] = data
            raise

        # Publish the result atomically.
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    # Convenience helpers (also lock-protected).
    def has_job(self, job_id):
        with self._lock:
            return job_id in self.jobs

    def pending_jobs(self):
        with self._lock:
            return list(self.jobs)