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
        # Step 1: Atomically "claim" the job.
        # We use pop() inside the lock so that only one thread can 
        # successfully retrieve the data for a specific job_id.
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Step 2: Run the processor outside the lock.
        # This is crucial! If we kept the lock during the processor call, 
        # the entire queue would be blocked, and no other jobs could be 
        # added or processed until this one finished.
        result = processor(data)

        # Step 3: Atomically store the result.
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

# --- Example Usage / Test ---
if __name__ == "__main__":
    import time

    queue = JobQueue()

    def heavy_task(n):
        time.sleep(1)  # Simulate work
        return n * n

    # Adding a job
    queue.add_job("job1", 10)

    # Simulate multiple threads trying to process the same job simultaneously
    def worker():
        success = queue.process_job("job1", heavy_task)
        print(f"Worker {threading.current_thread().name} success: {success}")

    threads = []
    for i in range(5):
        t = threading.Thread(target=worker, name=f"T{i}")
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    print(f"Final Result: {queue.get_result('job1')}")