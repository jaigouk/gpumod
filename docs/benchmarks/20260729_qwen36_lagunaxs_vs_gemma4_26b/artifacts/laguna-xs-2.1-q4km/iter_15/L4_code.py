import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Lock for synchronization

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Process the data while holding the lock
            result = processor(data)

            # Store the result and delete the job from the queue atomically
            self.results[job_id] = result
            del self.jobs[job_id]

        return True  # Released outside of the with block to allow it to be executed after lock release

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)