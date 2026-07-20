import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # The lock ensures that only one thread can modify the dictionaries at a time
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. Atomically extract the job to prevent multiple threads from picking it up
        with self._lock:
            if job_id not in self.jobs:
                return False
            # .pop() removes the key and returns the value in one atomic step
            data = self.jobs.pop(job_id)

        # 2. Run the processor OUTSIDE the lock.
        # This is crucial so that other threads can add or process other jobs
        # while this thread is performing a long-running computation.
        result = processor(data)

        # 3. Atomically store the result
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

# --- Example Usage / Test Case ---
if __name__ == "__main__":
    import time
    import random

    def slow_processor(data):
        time.sleep(random.uniform(0.1, 0.5))  # Simulate work
        return data * 2

    queue = JobQueue()
    threads = []

    # Add jobs and start processing them in parallel
    for i in range(10):
        queue.add_job(i, i)
        t = threading.Thread(target=queue.process_job, args=(i, slow_processor))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    # Verify results
    for i in range(10):
        print(f"Job {i} result: {queue.get_result(i)}")