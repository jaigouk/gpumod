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
        # We need to atomically check for the job and remove it to prevent
        # multiple threads from processing the same job (race condition).
        data = None
        with self.lock:
            if job_id in self.jobs:
                # Atomically retrieve and remove the job (claim it)
                # This ensures no other thread can pick up this job while we process it.
                data = self.jobs.pop(job_id)
            else:
                return False

        # Process the job outside the lock to allow concurrency.
        # Other threads can add jobs or process different jobs while this one runs.
        result = processor(data)

        # Protect the shared 'results' dictionary
        with self.lock:
            self.results[job_id] = result
            # Note: The job was already removed from self.jobs when we popped it,
            # so the explicit 'del self.jobs[job_id]' is no longer needed.
        return True

    def get_result(self, job_id):
        # Protect the shared 'results' dictionary
        with self.lock:
            return self.results.get(job_id)