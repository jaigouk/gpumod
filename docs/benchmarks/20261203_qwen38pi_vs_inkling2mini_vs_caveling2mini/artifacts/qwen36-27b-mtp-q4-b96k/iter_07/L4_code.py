import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared data
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        # Acquire lock before writing to shared dictionary
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to protect the critical section involving 
        # checking, reading, deleting jobs, and writing results.
        with self._lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Note: We hold the lock during processing to strictly maintain 
            # the original logic flow (where the job remains in the queue 
            # until processing is complete). This prevents other threads 
            # from adding a new job with the same ID and overwriting the data 
            # we are currently processing.
            result = processor(data)

            # Write result and remove job atomically
            self.results[job_id] = result
            del self.jobs[job_id]
            return True

    def get_result(self, job_id):
        # Acquire lock before reading shared dictionary to ensure consistency
        with self._lock:
            return self.results.get(job_id)