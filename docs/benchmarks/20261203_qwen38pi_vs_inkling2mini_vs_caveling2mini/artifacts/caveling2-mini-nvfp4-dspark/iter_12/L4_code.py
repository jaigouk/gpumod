import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically check and claim the job
        with self.lock:
            data = self.jobs.pop(job_id, None)
        if data is None:
            return False

        # Process outside the lock so jobs run concurrently
        try:
            result = processor(data)
        except Exception:
            # Re-queue so the job isn't lost
            with self.lock:
                self.jobs[job_id] = data
            raise

        with self.lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)