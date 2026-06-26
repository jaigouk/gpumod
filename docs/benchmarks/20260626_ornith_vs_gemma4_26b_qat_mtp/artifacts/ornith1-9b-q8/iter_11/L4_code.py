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
        with self._lock:
            if job_id not in self.jobs:
                return False

            # Snapshot the data under the lock to avoid holding it during processing
            data = self.jobs[job_id]
            del self.jobs[job_id]

        # Execute the processor outside the lock to avoid blocking other threads
        result = processor(data)

        with self._lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)