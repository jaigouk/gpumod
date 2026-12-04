import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to protect shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # Protect the shared 'jobs' dictionary
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Acquire lock to safely check and claim the job atomically.
        # We must remove the job from the queue immediately upon claim to prevent
        # multiple threads from processing the same job (Race Condition).
        with self.lock:
            if job_id not in self.jobs:
                return False
            # Atomically retrieve and remove the job data
            data = self.jobs.pop(job_id)

        # Execute the processor outside the lock.
        # Holding the lock during processing would block other threads 
        # from adding jobs or retrieving results.
        result = processor(data)

        # Acquire lock to safely store the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # Protect the shared 'results' dictionary
        with self.lock:
            return self.results.get(job_id)