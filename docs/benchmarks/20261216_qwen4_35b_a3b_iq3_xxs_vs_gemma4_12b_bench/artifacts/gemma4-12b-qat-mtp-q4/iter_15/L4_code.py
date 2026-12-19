import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A lock to synchronize access to the shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        data = None

        # Step 1: Atomically check and remove the job from the queue
        with self.lock:
            if job_id not in self.jobs:
                return False
            # .pop() removes the item and returns it in one atomic step
            data = self.jobs.pop(job_id)

        # Step 2: Process the job outside of the lock.
        # This allows multiple threads to run different processors concurrently.
        result = processor(data)

        # Step 3: Re-acquire the lock to save the result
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

    # Simulate adding jobs
    for i in range(5):
        queue.add_job(i, f"Data_{i}")

    def slow_processor(data):
        time.sleep(random.uniform(0.1, 0.5))
        return f"Processed({data})"

    # Simulate multiple threads trying to process jobs
    threads = []
    for i in range(5):
        t = threading.Thread(target=queue.process_job, args=(i, slow_processor))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    print(queue.results)