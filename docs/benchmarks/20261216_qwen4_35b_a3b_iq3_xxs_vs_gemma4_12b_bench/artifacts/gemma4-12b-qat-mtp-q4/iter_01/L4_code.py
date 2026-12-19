import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        data = None

        # Step 1: Atomically check and "claim" the job
        with self.lock:
            if job_id not in self.jobs:
                return False
            # Using .pop() removes the job immediately so no other 
            # thread can process it simultaneously.
            data = self.jobs.pop(job_id)

        # Step 2: Process the job outside the lock.
        # This allows other threads to add or process different jobs 
        # while this one is working.
        result = processor(data)

        # Step 3: Atomically save the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)