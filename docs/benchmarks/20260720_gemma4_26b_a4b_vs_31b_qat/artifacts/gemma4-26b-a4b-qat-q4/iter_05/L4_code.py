import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A lock to protect access to the shared dictionaries
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. Atomically check if the job exists and remove it from the queue.
        # This ensures only one thread can "own" this specific job.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # 2. Perform the heavy lifting OUTSIDE the lock.
        # This allows other threads to add/remove jobs or process other jobs.
        result = processor(data)

        # 3. Atomically store the result.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

# --- Example Usage / Test Case ---
if __name__ == "__main__":
    import time

    def heavy_task(n):
        time.sleep(0.1)  # Simulate work
        return n * 2

    queue = JobQueue()

    # Add multiple jobs
    for i in range(5):
        queue.add_job(f"job_{i}", i)

    # Define a worker function for threads
    def worker(job_id):
        queue.process_job(job_id, heavy_task)

    # Create multiple threads trying to process the same jobs to test robustness
    threads = []
    for i in range(5):
        # We launch two threads for every job to try and trigger a race condition
        for _ in range(2):
            t = threading.Thread(target=worker, args=(f"job_{i}",))
            threads.append(t)
            t.start()

    for t in threads:
        t.join()

    # Verify results
    for i in range(5):
        print(f"Job {i} result: {queue.get_result(f'job_{i}')}")