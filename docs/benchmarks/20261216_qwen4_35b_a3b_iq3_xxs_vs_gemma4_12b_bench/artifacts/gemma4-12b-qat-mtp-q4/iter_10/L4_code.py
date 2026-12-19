import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to the dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        data = None

        # Phase 1: Claim the job
        # We use a lock to ensure that only one thread can "pop" a job 
        # from the dictionary at a time.
        with self.lock:
            if job_id not in self.jobs:
                return False

            # .pop() removes the item and returns it atomically relative to the lock
            data = self.jobs.pop(job_id)

        # Phase 2: Execute the processor
        # We do NOT hold the lock during the processing phase.
        # This allows multiple threads to run different processors in parallel.
        result = processor(data)

        # Phase 3: Store the result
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

    def sample_processor(data):
        # Simulate a time-consuming task
        time.sleep(random.random())
        return f"Processed: {data}"

    # Add jobs
    for i in range(5):
        queue.add_job(i, f"Data_{i}")

    # Simulate multiple threads processing jobs simultaneously
    threads = []
    for i in range(5):
        t = threading.Thread(target=queue.process_job, args=(i, sample_processor))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    # Print results
    for i in range(5):
        print(f"Job {i}: {queue.get_result(i)}")