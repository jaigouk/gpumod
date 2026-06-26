import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to protect access to the shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        data = None

        # Critical Section: Check existence and "claim" the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # Retrieve the data and immediately remove the job from the queue
            # This ensures no other thread can pick up the same job_id
            data = self.jobs.pop(job_id)

        # Processing happens OUTSIDE the lock. 
        # This allows multiple threads to run processors in parallel.
        result = processor(data)

        # Critical Section: Save the result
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
        time.sleep(random.uniform(0.1, 0.5))  # Simulate work
        return f"Processed: {data}"

    # Add some jobs
    for i in range(5):
        queue.add_job(i, f"Data_{i}")

    # Simulate concurrent processing
    threads = []
    for i in range(5):
        t = threading.Thread(target=queue.process_job, args=(i, slow_processor))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    # Print results
    for i in range(5):
        print(f"Job {i}: {queue.get_result(i)}")