import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # 1. Create a lock to synchronize access to shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # 2. Lock during write to shared dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 3. Lock to atomically check existence and remove the job.
        # We use pop() to claim the job, preventing other threads 
        # from processing the same ID concurrently.
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # 4. Process the job data outside the lock.
        # This avoids blocking other threads from adding or processing 
        # different jobs while this one is being computed.
        result = processor(data)

        # 5. Lock to safely write the result to the results dictionary
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # 6. Lock to safely read from the results dictionary
        with self.lock:
            return self.results.get(job_id)