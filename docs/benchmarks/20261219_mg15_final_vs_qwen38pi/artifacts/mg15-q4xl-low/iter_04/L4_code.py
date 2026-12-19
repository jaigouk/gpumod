import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # One lock protecting both dicts.
        # Only held for short, non-blocking dict operations —
        # never while running processor().
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: check existence and remove it
        # in one critical section. Only one thread can win;
        # all others see the job as gone and return False.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock so other jobs can proceed
        # concurrently and add_job / get_result aren't blocked.
        try:
            result = processor(data)
        except Exception:
            # Optionally: restore the job or record the failure.
            # Here, the job is consumed and no result is stored.
            raise

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)