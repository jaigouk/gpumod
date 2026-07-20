import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Lock to protect access to both jobs and results dictionaries
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # 1. Claim the job: Check existence and remove it atomically
        with self._lock:
            if job_id not in self.jobs:
                return False
            # Pop the job immediately so other threads cannot process it
            data = self.jobs.pop(job_id)

        # 2. Process the job: Perform the heavy lifting OUTSIDE the lock
        # This allows other threads to add or process other jobs concurrently
        result = processor(data)

        # 3. Store the result: Lock again to update the results dictionary
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

# --- Example Usage/Test ---
if __name__ == "__main__":
    import time
    import concurrent.futures

    def slow_processor(data):
        time.sleep(0.1)  # Simulate work
        return f"Processed {data}"

    jq = JobQueue()
    jq.add_job(1, "Task 1")

    # Attempt to process the same job with multiple threads
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        # We submit the same job_id multiple times to test the race condition
        futures = [executor.submit(jq.process_job, 1, slow_processor) for _ in range(5)]
        results = [f.result() for f in futures]

    # Only one thread should have returned True; others should be False
    print(f"Success counts: {results.count(True)}") 
    print(f"Failure counts: {results.count(False)}")
    print(f"Final Result: {jq.get_result(1)}")