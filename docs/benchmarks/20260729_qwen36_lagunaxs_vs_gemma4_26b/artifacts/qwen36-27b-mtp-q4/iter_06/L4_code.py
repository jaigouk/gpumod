import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to protect shared resources
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Protect the write operation to self.jobs
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire the lock to ensure atomic access to shared state
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Note: In a high-performance scenario, you might want to 
            # 'pop' the job here and process outside the lock to avoid 
            # blocking other threads. However, to strictly maintain the 
            # original logic (delete after processing) and ensure safety,
            # we perform the processing and state updates within the lock.
            result = processor(data)

            # These writes were the source of the race condition
            self.results[job_id] = result
            del self.jobs[job_id]

        return True

    def get_result(self, job_id):
        # Protect the read operation from self.results
        with self.lock:
            return self.results.get(job_id)