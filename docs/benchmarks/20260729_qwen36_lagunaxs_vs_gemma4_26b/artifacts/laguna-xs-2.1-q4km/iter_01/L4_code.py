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
        # Check and claim the job atomically to avoid race conditions
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs[job_id]
            # Immediately remove from jobs to ensure exclusive access
            del self.jobs[job_id]

        # Process the data without holding the lock (allowing parallelism for processing)
        result = processor(data)

        # Store the result and ensure atomicity with the lock
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)