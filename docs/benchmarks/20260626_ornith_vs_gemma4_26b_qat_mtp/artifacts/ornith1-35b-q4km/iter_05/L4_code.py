import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # 1. Initialize a Lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # 2. Acquire lock when modifying shared state
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 3. Acquire lock to ensure the check-read-write-delete sequence is atomic.
        # This prevents multiple threads from processing or overwriting results 
        # for the same job simultaneously.
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Execute the processor. 
            # Note: Holding the lock during processing serializes the work. 
            # For high-throughput systems, you might release the lock before 
            # calling processor(data), but that requires more complex state management.
            result = processor(data)

            # 4. Protected write and delete operations
            self.results[job_id] = result
            del self.jobs[job_id]

        return True

    def get_result(self, job_id):
        # 5. Acquire lock when reading shared state to ensure consistency
        with self.lock:
            return self.results.get(job_id)