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
        # Atomically remove the job so only one thread can process it
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock — processor may be slow,
        # and holding the lock would serialize all processing
        try:
            result = processor(data)
        except Exception:
            # Put the job back so it can be retried
            with self.lock:
                self.jobs[job_id] = data
            raise

        # Store the result atomically
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)