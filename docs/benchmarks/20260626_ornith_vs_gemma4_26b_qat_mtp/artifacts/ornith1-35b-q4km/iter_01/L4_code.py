import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Create a lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:
            # Check existence and retrieve data atomically
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Process the job. 
            # Note: We hold the lock during processing to ensure that
            # no other thread can modify self.jobs or self.results
            # for this job_id concurrently. This prevents race conditions
            # on the dictionary state and ensures the job is not 
            # processed or deleted by another thread while we are working on it.
            result = processor(data)

            # Store result and remove job atomically
            self.results[job_id] = result
            del self.jobs[job_id]
        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)