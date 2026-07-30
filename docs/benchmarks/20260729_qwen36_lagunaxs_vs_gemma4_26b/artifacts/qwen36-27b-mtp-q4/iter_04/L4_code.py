import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared data
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Protect the write to self.jobs
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Step 1: Acquire lock to safely check and claim the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # Remove the job from the queue immediately.
            # This ensures no other thread can pick up this job while it is being processed.
            # pop() is atomic within the lock.
            data = self.jobs.pop(job_id)

        # Step 2: Process the job outside the lock.
        # Releasing the lock here allows other threads to add or process other jobs
        # concurrently, which is crucial for performance.
        result = processor(data)

        # Step 3: Acquire lock again to safely store the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # Protect the read from self.results
        with self.lock:
            return self.results.get(job_id)