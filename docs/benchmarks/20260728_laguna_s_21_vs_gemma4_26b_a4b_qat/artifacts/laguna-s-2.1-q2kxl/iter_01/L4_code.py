import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Lock for synchronizing access to shared data

    def add_job(self, job_id, data):
        with self.lock:  # Acquire lock before modifying jobs dictionary
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:  # Acquire lock for the entire processing operation
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]
            result = processor(data)

            # Thread-safe writes to results and deletion from jobs
            self.results[job_id] = result
            del self.jobs[job_id]
        return True

    def get_result(self, job_id):
        with self.lock:  # Acquire lock before reading from results dictionary
            return self.results.get(job_id)