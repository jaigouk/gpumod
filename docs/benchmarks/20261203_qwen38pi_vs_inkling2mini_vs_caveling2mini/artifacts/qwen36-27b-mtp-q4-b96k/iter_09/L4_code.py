import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared data structures
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Protect write access to self.jobs
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire the lock to ensure atomicity of the check-read-process-delete sequence.
        # This prevents race conditions where multiple threads might process the same job
        # or corrupt the dictionaries.
        with self.lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Note: In a high-throughput production system, holding the lock during 
            # 'processor(data)' would serialize execution (making the queue single-threaded).
            # A more optimized design would atomically 'pop' the job here to release the lock,
            # but that would change the error-handling behavior of the original code 
            # (which keeps the job in the dict until success).
            result = processor(data)

            # BUG FIX: These operations are now protected by the lock.
            # This ensures that the result is written and the job is removed atomically
            # relative to other threads.
            self.results[job_id] = result
            del self.jobs[job_id]
            return True

    def get_result(self, job_id):
        # Protect read access for consistency
        with self.lock:
            return self.results.get(job_id)