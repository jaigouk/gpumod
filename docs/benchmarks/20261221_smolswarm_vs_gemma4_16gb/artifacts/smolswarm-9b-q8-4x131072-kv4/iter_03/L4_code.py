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
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]
            # Check again after acquiring lock but before releasing it
            # to prevent other threads from adding/deleting the same job
            if job_id not in self.jobs:
                return False

            # Release lock temporarily to avoid blocking other threads
            # during the actual processing (which could be long-running)
            del self.jobs[job_id]

        # Process outside the lock to avoid blocking
        result = processor(data)

        # Store result under lock
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)