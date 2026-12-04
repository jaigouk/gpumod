import threading

_MISSING = object()  # sentinel so a job whose data is None is still detected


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
        # Atomically check + remove the job (prevents double-processing)
        with self._lock:
            data = self.jobs.pop(job_id, _MISSING)

        if data is _MISSING:
            return False

        # Run the processor OUTSIDE the lock so jobs run concurrently
        try:
            result = processor(data)
        except Exception:
            # Re-queue so a failed job isn't silently lost
            with self._lock:
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)