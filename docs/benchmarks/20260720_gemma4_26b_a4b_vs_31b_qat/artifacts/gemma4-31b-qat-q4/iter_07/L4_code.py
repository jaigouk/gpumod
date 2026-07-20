import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to protect access to shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # 1. Critical Section: Check and claim the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # We "claim" the job by removing it from the queue immediately.
            # This prevents other threads from processing the same job_id.
            data = self.jobs.pop(job_id)

        # 2. Non-Critical Section: Execute the processor
        # We perform the actual work OUTSIDE the lock so other threads 
        # can add or process different jobs concurrently.
        try:
            result = processor(data)
        except Exception as e:
            # Optional: handle processor errors (e.g., put job back in queue)
            raise e

        # 3. Critical Section: Store the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)