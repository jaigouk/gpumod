import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared resources
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Acquire lock to ensure thread-safe addition of jobs
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to safely check and modify the jobs dictionary
        with self.lock:
            if job_id not in self.jobs:
                return False

            # Atomically retrieve and remove the job from the queue.
            # This 'claims' the job for the current thread, preventing
            # other threads from processing the same job_id concurrently.
            # We use pop() to get the data and remove it in one step.
            data = self.jobs.pop(job_id)

        # Process the job outside the lock to avoid blocking other threads.
        # This improves concurrency performance.
        result = processor(data)

        # Acquire lock again to safely store the result
        with self.lock:
            self.results[job_id] = result
            # Note: The job was already removed from self.jobs via pop() above,
            # so we do not need to delete it here again.

        return True

    def get_result(self, job_id):
        # Acquire lock for thread-safe reading of results
        with self.lock:
            return self.results.get(job_id)