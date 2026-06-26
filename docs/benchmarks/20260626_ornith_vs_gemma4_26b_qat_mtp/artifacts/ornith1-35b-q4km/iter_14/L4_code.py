import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # 1. Create a lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # 2. Lock access to the jobs dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 3. Lock the critical section where we check and claim the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # Retrieve data and remove from queue immediately to prevent 
            # another thread from picking up the same job_id concurrently.
            data = self.jobs[job_id]
            del self.jobs[job_id]

        # 4. Process the data outside the lock. 
        # This allows other threads to pick up different jobs while this one runs.
        result = processor(data)

        # 5. Lock again to safely write the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # 6. Lock access to the results dictionary
        with self.lock:
            return self.results.get(job_id)