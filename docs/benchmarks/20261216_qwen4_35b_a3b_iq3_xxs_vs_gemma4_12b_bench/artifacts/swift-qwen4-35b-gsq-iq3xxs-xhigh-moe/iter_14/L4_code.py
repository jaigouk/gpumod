import threading


class JobQueue:
    """Thread-safe job queue with single-consumption semantics.

    A single re-entrant lock guards all shared state. The user-supplied
    ``processor`` runs *outside* the lock, so jobs still execute in
    parallel; only the short state transitions are serialized.
    """

    def __init__(self):
        # RLock so a processor may safely call add_job()/get_result()
        # on the same queue without self-deadlocking.
        self._lock = threading.RLock()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. Atomically CLAIM the job. Only the thread that wins the pop
        #    proceeds, which eliminates both the check-then-act race and
        #    the duplicate `del`.
        with self._lock:
            if job_id not in self.jobs:
                return False          # missing, or already claimed by another thread
            data = self.jobs.pop(job_id)

        # 2. Run user code with no lock held -> real parallelism.
        try:
            result = processor(data)
        except BaseException:
            # Don't silently drop the job on failure; restore it so the
            # caller can retry (matches original behaviour, where the
            # exception left the job untouched).
            with self._lock:
                self.jobs[job_id] = data
            raise

        # 3. Publish the result.
        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)