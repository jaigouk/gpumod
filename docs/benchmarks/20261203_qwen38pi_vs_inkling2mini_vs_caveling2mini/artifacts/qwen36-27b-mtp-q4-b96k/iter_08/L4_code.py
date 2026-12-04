import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Lock is needed here to prevent race conditions with process_job
        # or concurrent add_job calls modifying self.jobs.
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to safely check and remove the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # Atomically remove the job from the queue.
            # This "claims" the job, ensuring no other thread can process it.
            # We use pop() instead of get() + del to make this atomic.
            data = self.jobs.pop(job_id)

        # Process the job outside the lock to allow other threads 
        # to add jobs or process other jobs concurrently.
        result = processor(data)

        # Acquire lock again to safely store the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # Lock is needed to ensure we read a consistent state 
        # relative to writes in process_job.
        with self.lock:
            return self.results.get(job_id)