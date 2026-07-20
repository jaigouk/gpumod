import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to the shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # Phase 1: Claim the job
        # We use the lock only to check and remove the job from the queue.
        # This ensures that only one thread can "claim" a specific job.
        with self.lock:
            if job_id not in self.jobs:
                return False
            # .pop() removes the job immediately so other threads can't claim it
            data = self.jobs.pop(job_id)

        # Phase 2: Process the job
        # We perform the processing OUTSIDE the lock. 
        # If processor() is slow, other threads can still add or process other jobs.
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
    import concurrent.futures

    def dummy_processor(data):
        time.sleep(0.1) # Simulate work
        return f"Processed {data}"

    jq = JobQueue()
    job_id = jq.add_job("job1", "Some Data")

    # Simulate multiple threads trying to process the same job
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(jq.process_job, job_id, dummy_processor) for _ in range(5)]
        results = [f.result() for f in futures]

    # Only one thread should have returned True (successfully processed)
    print(f"Process outcomes: {results}") 
    print(f"Final Result: {jq.get_result(job_id)}")