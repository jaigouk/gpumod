import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # 1. Initialize a lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # 2. Lock access to the shared 'jobs' dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 3. Lock the entire critical section to prevent race conditions
        # Note: Holding the lock during 'processor(data)' serializes execution.
        # For high-performance scenarios, one might 'pop' the job from the dict 
        # inside the lock, release the lock, process the data, and re-acquire 
        # the lock to store the result. However, locking the whole block 
        # guarantees the safest fix for the described race condition.
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Process the job
            result = processor(data)

            # BUG FIX: This write is now protected by the lock
            self.results[job_id] = result

            del self.jobs[job_id]
        return True

    def get_result(self, job_id):
        # 4. Lock access to the shared 'results' dictionary
        with self.lock:
            return self.results.get(job_id)