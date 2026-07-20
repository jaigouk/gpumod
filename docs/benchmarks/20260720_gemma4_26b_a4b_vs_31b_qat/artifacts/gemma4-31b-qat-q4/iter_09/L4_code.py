import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Create a lock to synchronize access to shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # 1. Critical Section: Safely extract the data and remove the job
        with self.lock:
            if job_id not in self.jobs:
                return False
            # Pop the data immediately so no other thread can process this job
            data = self.jobs.pop(job_id)

        # 2. Non-Critical Section: Execute the processor outside the lock.
        # This allows other threads to add/get jobs while this one is working.
        result = processor(data)

        # 3. Critical Section: Safely write the result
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
        time.sleep(0.1) # Simulate work
        return data * 2

    queue = JobQueue()
    job_id = queue.add_job("task1", 10)

    # Simulate multiple threads trying to process the same job
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        # All 5 threads try to process "task1"
        # Only one should return True; others should return False
        futures = [executor.submit(queue.process_job, job_id, slow_processor) for _ in range(5)]
        results = [f.result() for f in futures]

    print(f"Processing results (only one True expected): {results}")
    print(f"Final result: {queue.get_result(job_id)}")