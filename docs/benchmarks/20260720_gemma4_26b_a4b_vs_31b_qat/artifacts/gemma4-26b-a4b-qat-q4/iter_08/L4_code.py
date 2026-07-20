import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A lock to protect access to the shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. ATOMIC CLAIM: Check if job exists and remove it from the queue immediately.
        # This prevents multiple threads from picking up the same job.
        with self.lock:
            if job_id not in self.jobs:
                return False
            # .pop() is used to get the data and remove the key in one atomic-like step
            data = self.jobs.pop(job_id)

        # 2. EXECUTION: Perform the heavy lifting OUTSIDE the lock.
        # This allows other threads to add/process other jobs while this one runs.
        result = processor(data)

        # 3. ATOMIC STORE: Save the result safely.
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

# --- Demonstration of the fix ---
if __name__ == "__main__":
    import time

    queue = JobQueue()

    def heavy_task(n):
        time.sleep(1)  # Simulate work
        return n * n

    # Add a job
    queue.add_job(1, 10)

    # Simulate multiple threads trying to process the SAME job simultaneously
    def worker():
        success = queue.process_job(1, heavy_task)
        print(f"Worker success: {success}")

    threads = [threading.Thread(target=worker) for _ in range(5)]

    for t in threads:
        t.start()

    for t in threads:
        t.join()

    print(f"Final Result: {queue.get_result(1)}")