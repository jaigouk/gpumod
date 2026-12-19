import threading


class JobQueue:
    """Thread-safe job queue.

    Shared state is guarded by a single mutex. The lock is held only for
    state mutations, never across user-supplied callbacks, so processing
    remains concurrent.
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
        # Atomic claim: check membership and remove under the same lock.
        # Exactly one thread can win, so the job is processed exactly once.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        try:
            result = processor(data)          # runs unlocked -> concurrency preserved
        except BaseException:
            # Roll back the claim so the job isn't silently lost.
            with self._lock:
                self.jobs.setdefault(job_id, data)
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    def has_job(self, job_id):
        with self._lock:
            return job_id in self.jobs

    def pending_count(self):
        with self._lock:
            return len(self.jobs)