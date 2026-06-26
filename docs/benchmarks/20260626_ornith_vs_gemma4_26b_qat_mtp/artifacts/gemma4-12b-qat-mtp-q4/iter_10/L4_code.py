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
        # We use a lock to ensure that only one thread can pop the job at a time
        with self.lock:
            if job_id not in self.jobs:
                return False
            # pop() removes the item and returns it, making it thread-safe
            data = self.jobs.pop(job_id)

        # Step 2: Process the data
        # We do NOT hold the lock here. This allows multiple threads 
        # to run the processor() function in parallel.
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