import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Protect write to shared dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. Critical Section: Check and Claim Job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # Atomically retrieve data and remove the job from the queue.
            # This "claims" the job, ensuring no other thread processes it.
            # Note: The original code deleted the job at the end, but for thread safety
            # and performance (releasing the lock during processing), we remove it here.
            data = self.jobs.pop(job_id)

        # 2. Process Job (Outside Lock)
        # We release the lock here so other threads can add/process jobs 
        # while this one is working.
        result = processor(data)

        # 3. Critical Section: Store Result
        with self.lock:
            self.results[job_id] = result
            # The job was already removed from self.jobs in step 1.
            # The original 'del self.jobs[job_id]' at the end is removed 
            # to avoid KeyError and redundant operations.

        return True

    def get_result(self, job_id):
        # Protect read from shared dictionary
        with self.lock:
            return self.results.get(job_id)