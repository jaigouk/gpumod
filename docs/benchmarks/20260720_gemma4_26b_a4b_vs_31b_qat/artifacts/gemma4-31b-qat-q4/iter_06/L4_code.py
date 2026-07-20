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
        # 1. Atomically check for existence and "claim" the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # Remove the job immediately so no other thread can claim it
            data = self.jobs.pop(job_id)

        # 2. Process the job OUTSIDE the lock.
        # This allows other threads to add/process other jobs in parallel.
        result = processor(data)

        # 3. Atomically store the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

# --- Example Usage/Test ---
if __name__ == "__main__":
    import time
    import concurrent.futures

    def slow_processor(data):
        time.sleep(0.1) # Simulate heavy work
        return data * 2

    jq = JobQueue()
    jq.add_job(1, 10)

    # Attempt to process the same job with multiple threads
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        # Map the same job_id to multiple threads
        futures = [executor.submit(jq.process_job, 1, slow_processor) for _ in range(5)]
        results = [f.result() for f in futures]

    # Only one thread should have returned True; others should return False
    print(f"Process results: {results}") 
    print(f"Job 1 result: {jq.get_result(1)}")