import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Guards all reads and writes of jobs/results. No nesting occurs, so
        # a plain Lock is sufficient.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Claim the job atomically. `pop` under the lock means exactly one
        # thread can ever win a given job_id, which removes the TOCTOU window
        # and eliminates the KeyError.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # The processor runs OUTSIDE the lock, so slow work does not block
        # add_job / get_result / other workers, and the processor is free to
        # call back into the queue without deadlocking.
        try:
            result = processor(data)
        except Exception:
            # Return the job to the queue rather than silently losing it.
            with self._lock:
                self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)