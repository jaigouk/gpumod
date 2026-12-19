import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to the dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        data = None

        # Step 1: Atomically "claim" the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # Extract data and remove from the queue immediately
            # This prevents other threads from picking up the same job_id
            data = self.jobs.pop(job_id)

        # Step 2: Process the job outside the lock
        # This allows multiple threads to run the processor() concurrently
        try:
            result = processor(data)
        except Exception as e:
            print(f"Error processing job {job_id}: {e}")
            return False

        # Step 3: Atomically store the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)