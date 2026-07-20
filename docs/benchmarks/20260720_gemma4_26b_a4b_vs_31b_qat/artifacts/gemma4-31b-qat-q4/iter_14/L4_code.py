import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to protect access to shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # 1. Atomically "claim" the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # We pop the data immediately. This marks the job as "in-progress"
            # so other threads cannot attempt to process the same job_id.
            data = self.jobs.pop(job_id)

        # 2. Execute the processor OUTSIDE the lock.
        # This is critical: if we held the lock here, only one thread 
        # could process a job at a time, destroying performance.
        result = processor(data)

        # 3. Atomically save the result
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
        time.sleep(0.1)  # Simulate work
        return f"Processed {data}"

    queue = JobQueue()
    queue.add_job(1, "Task A")

    # Try to process the same job with multiple threads simultaneously
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        # All 5 threads try to process job 1
        futures = [executor.submit(queue.process_job, 1, slow_processor) for _ in range(5)]
        results = [f.result() for f in futures]

    # Only one thread should have returned True, others False
    print(f"Success count: {results.count(True)}")  # Should be 1
    print(f"Result: {queue.get_result(1)}")         # Should be 'Processed Task A'