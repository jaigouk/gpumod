import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A single lock is sufficient to protect the integrity of the dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. ATOMIC CLAIM PHASE
        # We use a lock to check if the job exists and remove it immediately.
        # This ensures only ONE thread "claims" the job for processing.
        with self.lock:
            if job_id not in self.jobs:
                return False

            # .pop() removes the item and returns it in one atomic step 
            # while we are inside the lock.
            data = self.jobs.pop(job_id)

        # 2. PROCESSING PHASE
        # We perform the heavy lifting OUTSIDE the lock.
        # This allows other threads to add jobs or process other jobs concurrently.
        result = processor(data)

        # 3. RESULT STORAGE PHASE
        # We re-acquire the lock to safely write the result to the shared dictionary.
        with self.lock:
            self.results[job_id] = result
            return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

# --- Testing the fix ---
if __name__ == "__main__":
    import time

    def slow_processor(data):
        time.sleep(0.5)  # Simulate heavy work
        return data * 2

    queue = JobQueue()
    queue.add_job(1, 10)
    queue.add_job(1, 20) # Same ID, testing race condition

    def worker(qid):
        success = queue.process_job(qid, slow_processor)
        print(f"Thread for job {qid} success: {success}")

    # Start multiple threads trying to process the same job ID
    threads = [threading.Thread(target=worker, args=(1,)) for _ in range(5)]

    for t in threads:
        t.start()
    for t in threads:
        t.join()

    print(f"Final Result: {queue.get_result(1)}")