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
        # under the same lock hold. This prevents two threads from
        # both seeing the job and processing it concurrently.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Run user code outside the lock so other jobs can be
        # added / claimed / completed in parallel.
        result = processor(data)

        # Only the shared-state write needs the lock.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)