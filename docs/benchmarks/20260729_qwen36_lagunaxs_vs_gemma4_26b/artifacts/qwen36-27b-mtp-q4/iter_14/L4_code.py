import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Lock is required to prevent race conditions when adding to the shared dict
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to safely check and claim the job
        with self.lock:
            # Atomically retrieve and remove the job from the queue.
            # Using pop() prevents other threads from picking up the same job
            # and avoids the race condition where a job is deleted by another thread
            # before this thread tries to delete it.
            data = self.jobs.pop(job_id, None)

            if data is None:
                return False

        # Process the job OUTSIDE the lock.
        # This allows other threads to add or process different jobs concurrently.
        result = processor(data)

        # Acquire lock again to safely store the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # Lock is good practice for consistency, though dict reads are often atomic
        with self.lock:
            return self.results.get(job_id)