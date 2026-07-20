import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A lock ensures that only one thread can modify the 
        # internal state of the dictionary at a time.
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. Atomically check and remove the job from the queue.
        # We use .pop() inside the lock so that even if multiple threads 
        # attempt to process the same ID, only one will successfully get the data.
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # 2. Run the processor OUTSIDE the lock.
        # It is critical NOT to hold the lock while running the processor, 
        # otherwise, the entire job queue becomes synchronous (one at a time), 
        # defeating the purpose of multi-threading.
        result = processor(data)

        # 3. Atomically store the result.
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

# --- Example Usage/Test ---
if __name__ == "__main__":
    import time
    import random

    queue = JobQueue()

    def slow_processor(data):
        time.sleep(random.uniform(0.1, 0.5))  # Simulate work
        return f"Processed: {data}"

    def worker(q, job_id):
        success = q.process_job(job_id, slow_processor)
        if success:
            print(f"Thread {threading.current_thread().name} successfully processed {job_id}")
        else:
            print(f"Thread {threading.current_thread().name} failed to process {job_id} (already taken)")

    # Add a single job
    queue.add_job("job_1", "some data")

    # Launch multiple threads to try and process the SAME job simultaneously
    threads = []
    for i in range(5):
        t = threading.Thread(target=worker, args=(queue, "job_1"), name=f"T{i}")
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    print(f"Final Result: {queue.get_result('job_1')}")