import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to protect access to the dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # 1. Claim the job: Remove it from the queue immediately within the lock.
        # This ensures only one thread can ever process a specific job_id.
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # 2. Process the job: Perform the heavy lifting OUTSIDE the lock.
        # This allows other threads to add/process different jobs concurrently.
        try:
            result = processor(data)
        except Exception as e:
            # Handle potential processor errors to prevent result loss
            print(f"Error processing job {job_id}: {e}")
            return False

        # 3. Store the result: Re-acquire the lock to update the results dictionary.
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

    def dummy_processor(data):
        time.sleep(0.1)  # Simulate work
        return data * 2

    jq = JobQueue()
    jq.add_job(1, 10)

    # Simulate multiple threads trying to process the same job
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        # All 5 threads try to process job 1
        futures = [executor.submit(jq.process_job, 1, dummy_processor) for _ in range(5)]
        results = [f.result() for f in futures]

    # Only one thread should have returned True (successfully processed)
    print(f"Processing results: {results}") 
    print(f"Success count: {sum(results)}") # Should be 1
    print(f"Final Result: {jq.get_result(1)}") # Should be 20