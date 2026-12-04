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
        # Atomically claim the job: check-and-pop in one critical section.
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Run the processor WITHOUT holding the lock, so jobs process in parallel.
        try:
            result = processor(data)
        except Exception:
            # Re-queue so the job can be retried by another worker.
            with self.lock:
                self.jobs[job_id] = data
            raise

        with self.lock:
            self.results[job_id] = result
        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)