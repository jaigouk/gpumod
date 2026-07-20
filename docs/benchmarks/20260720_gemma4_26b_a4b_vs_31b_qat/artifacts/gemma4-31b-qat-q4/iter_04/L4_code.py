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
        # 1. Critical Section: Extract the job and remove it from the queue immediately.
        # This ensures that only one thread can "claim" a specific job.
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # 2. Processing: Execute the processor OUTSIDE the lock.
        # This allows other threads to add or process other jobs concurrently.
        try:
            result = processor(data)
        except Exception as e:
            # Handle potential processor errors so the result store isn't left hanging
            result = e 

        # 3. Critical Section: Store the result.
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

# --- Example Usage ---
if __name__ == "__main__":
    import time
    import concurrent.futures

    def dummy_processor(data):
        time.sleep(0.1) # Simulate work
        return f"Processed {data}"

    queue = JobQueue()
    job_id = queue.add_job("job1", "some data")

    # Simulate multiple threads trying to process the same job
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(queue.process_job, job_id, dummy_processor) for _ in range(5)]
        results = [f.result() for f in futures]

    # Only one thread should have successfully processed the job
    print(f"Processing success counts: {results.count(True)}") # Expected: 1
    print(f"Result: {queue.get_result(job_id)}")               # Expected: Processed some data