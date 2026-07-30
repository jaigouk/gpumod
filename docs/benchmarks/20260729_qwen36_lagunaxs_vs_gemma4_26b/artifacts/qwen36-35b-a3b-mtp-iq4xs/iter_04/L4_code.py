import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # FIX: Initialize a lock to synchronize access to shared state
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        # FIX: Lock access to self.jobs to prevent race conditions during insertion
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # FIX: Lock access to check existence and remove the job atomically.
        # This ensures that only one thread can claim and process a specific job.
        with self.lock:
            if job_id not in self.jobs:
                return False

            # pop() retrieves the value and removes the key in one atomic step.
            data = self.jobs.pop(job_id)

        # Process the job OUTSIDE the lock.
        # This allows other threads to add jobs or check results while this one is running.
        # (Assuming the processor function itself is thread-safe regarding its inputs)
        result = processor(data)

        # FIX: Lock access to self.results to safely store the outcome
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        # FIX: Lock access to self.results to ensure consistent reads
        with self.lock:
            return self.results.get(job_id)