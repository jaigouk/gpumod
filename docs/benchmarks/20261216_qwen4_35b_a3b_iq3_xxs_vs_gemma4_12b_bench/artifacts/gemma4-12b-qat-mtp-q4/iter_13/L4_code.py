import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A lock to synchronize access to the jobs and results dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # Step 1: Atomically "claim" the job by removing it from the dict
        with self.lock:
            # .pop() removes the key and returns the value, 
            # or None if the key doesn't exist.
            data = self.jobs.pop(job_id, None)

        # If data is None, the job was either already processed 
        # or never existed.
        if data is None:
            return False

        # Step 2: Run the processor outside the lock.
        # This allows multiple threads to run different processors concurrently.
        result = processor(data)

        # Step 3: Securely store the result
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

    def slow_processor(data):
        time.sleep(random.random()) # Simulate work
        return f"Processed: {data}"

    # Add jobs
    for i in range(5):
        queue.add_job(i, f"Data_{i}")

    # Simulate multiple threads processing jobs
    threads = []
    for i in range(5):
        t = threading.Thread(target=queue.process_job, args=(i, slow_processor))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    # Verify results
    for i in range(5):
        print(f"Job {i} result: {queue.get_result(i)}")