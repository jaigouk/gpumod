import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock for thread-safe dictionary access
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        data = None

        # Step 1: Atomically "claim" the job from the queue
        with self.lock:
            if job_id not in self.jobs:
                return False
            # pop() removes and returns the value in one step
            data = self.jobs.pop(job_id)

        # Step 2: Execute the processor outside of the lock.
        # This prevents the entire queue from freezing while a single 
        # heavy job is being processed.
        result = processor(data)

        # Step 3: Atomically store the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

# --- Example Usage ---
if __name__ == "__main__":
    import time
    import random

    queue = JobQueue()

    def mock_processor(data):
        time.sleep(random.uniform(0.1, 0.5)) # Simulate work
        return f"Processed: {data}"

    # Add jobs
    for i in range(5):
        queue.add_job(i, f"Data_{i}")

    # Simulate multiple threads processing jobs simultaneously
    threads = []
    for i in range(5):
        t = threading.Thread(target=queue.process_job, args=(i, mock_processor))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    # Print results
    for i in range(5):
        print(f"Job {i} result: {queue.get_result(i)}")