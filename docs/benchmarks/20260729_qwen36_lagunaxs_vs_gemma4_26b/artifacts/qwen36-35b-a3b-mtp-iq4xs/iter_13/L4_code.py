import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # 1. Initialize a lock to manage concurrency
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # 2. Lock to safely add jobs
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 3. Lock to safely check and remove the job from the queue
        with self.lock:
            if job_id not in self.jobs:
                return False
            # pop() retrieves the data and removes it from the dict atomically.
            # This prevents multiple threads from processing the same job.
            data = self.jobs.pop(job_id)

        # 4. Process the job outside the lock to allow concurrency
        result = processor(data)

        # 5. Lock to safely write the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # 6. Lock to safely read the result
        with self.lock:
            return self.results.get(job_id)