import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Create a lock to synchronize access to shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # 1. Atomic Claim: Use the lock to check and remove the job immediately.
        # This ensures only one thread can "claim" the job for processing.
        with self.lock:
            if job_id not in self.jobs:
                return False
            # pop() removes the key and returns the value in one step
            data = self.jobs.pop(job_id)

        # 2. Process: Call the processor OUTSIDE the lock.
        # This allows other threads to claim/process other jobs concurrently.
        try:
            result = processor(data)
        except Exception as e:
            # Optional: Handle processor errors (e.g., put job back in queue)
            print(f"Error processing job {job_id}: {e}")
            return False

        # 3. Store Result: Lock again to write the result safely.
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

    def mock_processor(data):
        time.sleep(random.uniform(0.1, 0.5)) # Simulate work
        return f"Processed {data}"

    queue = JobQueue()
    queue.add_job(1, "Job Data 1")

    def worker():
        # Multiple threads attempting to process the same job ID
        if queue.process_job(1, mock_processor):
            print(f"Thread {threading.current_thread().name} succeeded")
        else:
            print(f"Thread {threading.current_thread().name} failed (job already taken)")

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads: t.start()
    for t in threads: t.join()

    print(f"Final Result: {queue.get_result(1)}")