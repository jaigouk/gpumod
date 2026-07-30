import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Initialize a lock for synchronization

    def add_job(self, job_id, data):
        with self.lock:  # Ensure mutual exclusion when adding a job
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        result_data = None
        with self.lock:  # Acquire the lock to safely access/modify jobs and results
            if job_id not in self.jobs:
                return False
            data = self.jobs[job_id]
            del self.jobs[job_id]  # Remove job immediately under lock to prevent re-processing

        # Perform the computation without holding the lock (allows concurrency for CPU-bound work)
        result_data = processor(data)

        with self.lock:  # Acquire lock again before storing the result
            self.results[job_id] = result_data

        return True

    def get_result(self, job_id):
        with self.lock:  # Protect read access to results
            return self.results.get(job_id)