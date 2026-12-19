import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: check existence and remove it
        # in one locked operation. Only one thread can win this race.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock so other threads aren't blocked
        # by slow user code (and so processor may safely call back
        # into the queue without deadlocking).
        try:
            result = processor(data)
        except Exception:
            # Optionally: return the job for retry, or record the failure.
            # Here we leave it removed to preserve the original semantics.
            raise

        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)