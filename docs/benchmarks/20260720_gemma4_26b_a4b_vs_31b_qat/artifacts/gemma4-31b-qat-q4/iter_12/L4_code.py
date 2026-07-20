import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # 1. Critical Section: Safely extract the job data
        with self.lock:
            # .pop() removes the key and returns the value atomically 
            # relative to the lock, preventing other threads from 
            # processing the same job_id.
            data = self.jobs.pop(job_id, None)

        if data is None:
            return False

        # 2. Processing: Perform the work OUTSIDE the lock.
        # We do this so other threads can add or process different jobs
        # while this specific job is being computed.
        result = processor(data)

        # 3. Critical Section: Safely store the result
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
        time.sleep(0.1) # Simulate work
        return data * 2

    jq = JobQueue()
    jq.add_job(1, 10)

    # Simulate multiple threads trying to process the same job
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        # Submit the same job_id to multiple threads
        futures = [executor.submit(jq.process_job, 1, dummy_processor) for _ in range(5)]
        results = [f.result() for f in futures]

    # Only one thread should have returned True (successfully processed)
    print(f"Processed results: {results}") 
    print(f"Job result: {jq.get_result(1)}")
    assert results.count(True) == 1, "Race condition: Job was processed more than once!"