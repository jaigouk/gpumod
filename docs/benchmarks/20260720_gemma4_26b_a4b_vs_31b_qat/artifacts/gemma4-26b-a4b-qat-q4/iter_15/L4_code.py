import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A single lock is sufficient to protect the internal state
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. ATOMIC CLAIM: Check existence and remove job in one locked step.
        # This ensures only one thread ever "wins" the right to process this job.
        data = None
        with self._lock:
            if job_id in self.jobs:
                data = self.jobs.pop(job_id)
            else:
                return False

        # 2. EXECUTION: Run the processor OUTSIDE the lock.
        # This allows other threads to call add_job or process other jobs 
        # while this one is computing.
        try:
            result = processor(data)
            success = True
        except Exception:
            # In a real system, you'd handle or store errors here
            result = None
            success = False

        # 3. STORE RESULT: Re-acquire the lock to update the results dictionary.
        with self._lock:
            self.results[job_id] = result

        return success

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

# --- Testing the fix ---
if __name__ == "__main__":
    import time

    def slow_processor(data):
        time.sleep(1)  # Simulate heavy work
        return data * 2

    queue = JobQueue()

    # Add a job
    queue.add_job("task1", 10)

    # Define a worker function for threads
    def worker():
        success = queue.process_job("task1", slow_processor)
        print(f"Worker success: {success}")

    # Start two threads trying to process the same job simultaneously
    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)

    t1.start()
    t2.start()
    t1.join()
    t2.join()

    print(f"Final Result: {queue.get_result('task1')}")