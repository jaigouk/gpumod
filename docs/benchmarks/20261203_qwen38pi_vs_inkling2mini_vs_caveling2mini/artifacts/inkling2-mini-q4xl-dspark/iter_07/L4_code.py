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
        # Atomically claim the job: check and remove in a single critical section.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Run the processor OUTSIDE the lock. It's slow, user-supplied code;
        # holding the lock here would serialize all jobs and could deadlock.
        try:
            result = processor(data)
        except Exception:
            # Restore the job so it isn't silently lost; don't clobber a
            # job that was re-added while we were processing.
            with self._lock:
                if job_id not in self.jobs:
                    self.jobs[job_id] = data
            raise

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)