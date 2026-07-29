import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Lock to protect shared data

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]
            # We'll hold the lock while processing if needed, but for efficiency,
            # consider releasing the lock during processor(data) and re-acquiring it later.
            # However, doing so introduces complexity (like ensuring atomicity). For simplicity,
            # we keep the lock around both checks here. If processor is slow, it could block other threads.
        result = processor(data)  # Ideally outside of critical section; adjust accordingly based on requirements.

        with self.lock:
            # Re-check existence as another thread might have processed or deleted the job already
            if job_id not in self.jobs:
                return False

            self.results[job_id] = result
            del self.jobs[job_id]

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)