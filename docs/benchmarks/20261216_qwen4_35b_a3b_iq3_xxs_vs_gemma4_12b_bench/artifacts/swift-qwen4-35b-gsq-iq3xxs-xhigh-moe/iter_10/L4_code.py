import threading


class JobQueue:
    def __init__(self):
        # Single lock guards all shared state (jobs + results), so there is
        # no lock-ordering hazard. RLock not needed: no re-entrant acquisition.
        self._lock = threading.Lock()
        self.jobs = {}
        self.results = {}

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job. Only the thread that successfully removes
        # it from `jobs` performs the work, so the processor runs exactly once.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        try:
            result = processor(data)   # outside the lock: doesn't block others
        except BaseException:
            # Put the job back so a failing processor doesn't lose the work.
            with self._lock:
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

    # Optional helpers for introspection
    def pending_count(self):
        with self._lock:
            return len(self.jobs)

    def has_result(self, job_id):
        with self._lock:
            return job_id in self.results