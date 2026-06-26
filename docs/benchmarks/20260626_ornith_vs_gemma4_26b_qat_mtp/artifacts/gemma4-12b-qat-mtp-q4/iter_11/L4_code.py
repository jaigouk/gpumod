import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Create a lock to synchronize access to the shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        data = None

        # Step 1: Atomically check and remove the job from the queue
        with self.lock:
            if job_id not in self.jobs:
                return False
            # .pop() removes the item and returns it, ensuring only 
            # one thread can ever "claim" this job_id
            data = self.jobs.pop(job_id)

        # Step 2: Process the data outside of the lock.
        # This allows other threads to add or process different jobs
        # while this specific job is being computed.
        result = processor(data)

        # Step 3: Atomically store the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)