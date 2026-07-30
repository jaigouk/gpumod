import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # FIX: Initialize a Lock to synchronize access to shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # FIX: Lock the dictionary modification to prevent race conditions
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:
            if job_id not in self.jobs:
                return False

            # FIX: Remove the job from the queue immediately.
            # This prevents multiple threads from processing the same job.
            # We pop it here so that if the processor crashes, the job is 
            # considered "taken" (though error handling could be added).
            data = self.jobs.pop(job_id)

        # Process the data outside the lock to allow other threads to proceed
        # while this job is being processed.
        result = processor(data)

        with self.lock:
            # FIX: Lock the result dictionary modification
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # FIX: Lock for thread-safe reading of results
        with self.lock:
            return self.results.get(job_id)