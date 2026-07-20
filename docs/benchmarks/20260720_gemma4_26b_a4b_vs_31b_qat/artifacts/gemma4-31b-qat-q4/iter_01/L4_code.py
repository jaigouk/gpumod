import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to the shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # 1. Atomic "Check-and-Remove"
        # We use the lock to ensure only one thread can 'claim' a job.
        with self.lock:
            if job_id not in self.jobs:
                return False
            # Pop the data immediately so no other thread can process this job_id
            data = self.jobs.pop(job_id)

        # 2. Processing (Outside the lock)
        # We perform the heavy lifting outside the lock so other threads 
        # can add or process different jobs concurrently.
        result = processor(data)

        # 3. Atomic Write
        # Re-acquire the lock to safely write the result.
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

# --- Example Usage / Test ---
if __name__ == "__main__":
    import time
    import concurrent.futures

    def sample_processor(data):
        time.sleep(0.1)  # Simulate work
        return data * 2

    jq = JobQueue()
    jq.add_job(1, 10)

    # Attempt to process the same job with multiple threads
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        # All 5 threads try to process job 1, but only one should succeed
        futures = [executor.submit(jq.process_job, 1, sample_processor) for _ in range(5)]
        results = [f.result() for f in futures]

    print(f"Processing outcomes: {results}")  # Should be [True, False, False, False, False] (order varies)
    print(f"Result: {jq.get_result(1)}")      # Should be 20