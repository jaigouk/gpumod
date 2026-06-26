import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Create a lock to protect shared state from concurrent access
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        # Acquire the lock before modifying shared state
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire the lock to ensure atomicity of check, read, write, and delete
        with self._lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Perform processing. 
            # Note: Holding the lock during processing ensures thread safety,
            # though for very long-running processors, one might pop the job 
            # from the queue first, release the lock, process, and then re-lock to save results.
            result = processor(data)

            # These operations are now protected by the lock
            self.results[job_id] = result
            del self.jobs[job_id]
            return True

    def get_result(self, job_id):
        # Acquire the lock before reading shared state
        with self._lock:
            return self.results.get(job_id)