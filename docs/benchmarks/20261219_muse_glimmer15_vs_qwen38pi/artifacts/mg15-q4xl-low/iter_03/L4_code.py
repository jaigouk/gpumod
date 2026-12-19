import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Single lock protecting both `jobs` and `results`.
        # A re-entrant lock is used so helper methods / nested
        # acquisitions don't deadlock if needed.
        self._lock = threading.RLock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: check existence and remove it
        # from `jobs` under one lock acquisition.
        # This prevents two threads from processing the same job.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process OUTSIDE the lock so other threads aren't blocked
        # while a (potentially slow) processor runs.
        result = processor(data)

        # Store result atomically under the lock.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)