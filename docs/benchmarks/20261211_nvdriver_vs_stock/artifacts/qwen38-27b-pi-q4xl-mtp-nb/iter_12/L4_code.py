import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Use a lock to protect shared state
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Step 1: Atomically check and claim the job
        with self._lock:
            if job_id not in self.jobs:
                return False
            # Remove the job to prevent other threads from processing it
            data = self.jobs.pop(job_id)

        # Step 2: Process the data outside the lock to allow concurrency
        result = processor(data)

        # Step 3: Store the result under lock
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)