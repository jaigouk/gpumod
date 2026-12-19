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
        # Acquire lock to check and remove the job atomically
        with self._lock:
            if job_id not in self.jobs:
                return False

            # Remove the job from the queue immediately to prevent other threads from processing it
            data = self.jobs.pop(job_id)

        # Process the job outside the lock to avoid holding the lock during potentially long-running operations
        result = processor(data)

        # Acquire lock again to store the result
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)