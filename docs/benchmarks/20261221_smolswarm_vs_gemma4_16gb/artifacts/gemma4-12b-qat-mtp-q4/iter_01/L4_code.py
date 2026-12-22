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

        # Step 1: Atomically check and "claim" the job
        # We pop the job from the dictionary so no other thread can pick it up
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Step 2: Process the job outside of the lock
        # This is important: we don't want to hold the lock while 
        # the processor is running, otherwise we'd block the whole queue.
        try:
            result = processor(data)
        except Exception as e:
            # Optional: Handle or log processing errors here
            print(f"Error processing job {job_id}: {e}")
            return False

        # Step 3: Store the result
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
        time.sleep(random.random()) # Simulate work
        return f"Processed: {data}"

    # Add some jobs
    for i in range(5):
        queue.add_job(i, f"Data_{i}")

    # Simulate concurrent workers
    def worker(job_id):
        success = queue.process_job(job_id, slow_processor)
        if success:
            print(f"Job {job_id} finished.")
        else:
            print(f"Job {job_id} failed (already processed or missing).")

    threads = []
    # Try to process jobs concurrently (some threads might try the same ID)
    for i in range(5):
        t = threading.Thread(target=worker, args=(i,))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    print("Final Results:", queue.results)