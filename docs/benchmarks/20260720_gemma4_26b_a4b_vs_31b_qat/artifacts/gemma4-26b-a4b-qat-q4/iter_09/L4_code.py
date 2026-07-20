import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A lock to protect access to self.jobs and self.results
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. Acquire lock to check and remove the job atomically
        with self.lock:
            if job_id not in self.jobs:
                return False

            # pop() removes the job and returns its data in one atomic step
            # within this lock, ensuring no other thread can grab this job.
            data = self.jobs.pop(job_id)

        # 2. Perform the heavy lifting OUTSIDE the lock.
        # This allows other threads to add jobs or process other jobs 
        # while this thread is busy calculating.
        result = processor(data)

        # 3. Re-acquire the lock to safely write the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

# --- Testing the fix ---
if __name__ == "__main__":
    import time

    def heavy_task(n):
        time.sleep(1)  # Simulate work
        return n * n

    queue = JobQueue()
    queue.add_job(1, 10)
    queue.add_job(1, 20) # Same ID to test race condition prevention

    def worker(job_id):
        success = queue.process_job(job_id, heavy_task)
        print(f"Job {job_id} processing status: {success}")

    # Start two threads attempting to process the same job ID
    t1 = threading.Thread(target=worker, args=(1,))
    t2 = threading.Thread(target=worker, args=(1,))

    t1.start()
    t2.start()
    t1.join()
    t2.join()

    print(f"Result: {queue.get_result(1)}")