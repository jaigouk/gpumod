import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Lock to synchronize access to shared data

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire the lock to safely retrieve and remove the job
        with self.lock:
            if job_id not in self.jobs:
                return False
            # pop removes the job from the dictionary and returns it atomically
            data = self.jobs.pop(job_id)

        # Process data outside of the lock to avoid blocking other threads
        result = processor(data)

        # Lock again to safely store the result and prevent concurrent writes
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)