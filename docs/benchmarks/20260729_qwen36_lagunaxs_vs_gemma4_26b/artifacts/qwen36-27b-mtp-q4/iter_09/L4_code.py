import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # FIX: Initialize a lock to synchronize access to shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # FIX: Protect the shared 'jobs' dictionary from concurrent modification
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. Acquire lock to safely check job existence and retrieve data
        #    We must hold the lock while reading 'jobs' to prevent reading 
        #    a job that is being deleted or modified by another thread.
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs[job_id]
            # Note: We do not remove the job here to preserve the original logic
            # where the job remains in the queue until processing is successfully completed.
            # However, strictly speaking, this allows potential double-processing 
            # if called concurrently with the same ID, but we handle the aftermath safely below.

        # 2. Process the job outside the lock to allow concurrency.
        #    Releasing the lock here allows other threads to add or process jobs.
        result = processor(data)

        # 3. Acquire lock to safely update results and remove job
        #    This fixes the specific race condition where multiple threads write simultaneously
        #    and ensures atomic updates to shared state.
        with self.lock:
            self.results[job_id] = result

            # Safe deletion: check if the job is still in the queue before deleting.
            # This prevents a KeyError if another thread has already processed 
            # and removed this job (handling the race condition on deletion).
            if job_id in self.jobs:
                del self.jobs[job_id]

        return True

    def get_result(self, job_id):
        # FIX: Protect reading from the shared 'results' dictionary
        with self.lock:
            return self.results.get(job_id)