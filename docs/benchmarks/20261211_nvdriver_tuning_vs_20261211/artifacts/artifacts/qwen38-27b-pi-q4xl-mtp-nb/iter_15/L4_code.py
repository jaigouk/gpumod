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
        # Acquire the lock to ensure atomicity of the entire check-read-process-write-delete sequence
        with self._lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Perform processing inside the lock to prevent race conditions.
            # Note: If processor is very slow, this will hold the lock and block other threads.
            # For high-performance scenarios, you might want to use a more fine-grained locking strategy
            # or move processing outside the lock with additional safeguards (e.g., marking job as in-progress).
            result = processor(data)

            self.results[job_id] = result
            del self.jobs[job_id]

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)