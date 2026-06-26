import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # 1. Initialize a Lock to synchronize access to shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # 2. Acquire the lock before modifying shared state
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # 3. Acquire the lock for the entire processing transaction
        # This prevents multiple threads from reading/writing the same keys simultaneously
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Note: The processor runs while the lock is held. 
            # If the processor is very slow, this serializes the queue. 
            # For high performance, one might pop the data, release the lock, 
            # process, and re-lock to store the result, but this is the 
            # safest direct fix for the race condition described.
            result = processor(data)

            # 4. The critical section is now protected
            self.results[job_id] = result
            del self.jobs[job_id]
            return True

    def get_result(self, job_id):
        # 5. Acquire the lock for safe reading
        with self.lock:
            return self.results.get(job_id)