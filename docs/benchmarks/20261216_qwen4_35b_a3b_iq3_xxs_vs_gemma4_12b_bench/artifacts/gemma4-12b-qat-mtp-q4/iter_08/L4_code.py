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
        data = None

        # Step 1: Atomically "claim" the job by removing it from the queue
        with self.lock:
            if job_id not in self.jobs:
                return False
            # pop() removes the key and returns the value in one atomic operation
            data = self.jobs.pop(job_id)

        # Step 2: Process the data outside of the lock
        # This allows multiple threads to run the processor() in parallel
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
    queue.add_job("task1", 10)
    queue.add_job("task2", 20)

    def slow_processor(data):
        time.sleep(random.random())
        return data * 2

    # Simulating concurrent processing
    threads = []
    for i in range(2):
        t = threading.Thread(target=lambda: queue.process_job("task1", slow_processor))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    print(f"Result for task1: {queue.get_result('task1')}")