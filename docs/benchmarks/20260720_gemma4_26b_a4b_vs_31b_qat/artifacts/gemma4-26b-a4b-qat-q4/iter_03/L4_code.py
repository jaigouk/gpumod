import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A single lock is sufficient to protect both dictionaries
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. Claim the job atomically
        # We use pop() inside the lock so that only ONE thread can 
        # ever retrieve the data for a specific job_id.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # 2. Execute the processor OUTSIDE the lock
        # This allows other threads to call add_job or process_job 
        # while this heavy computation is running.
        try:
            result = processor(data)
        except Exception as e:
            # Handle potential errors in user-provided processor
            result = e
            return False

        # 3. Save the result atomically
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

# --- Example Usage / Test ---
if __name__ == "__main__":
    import time

    def slow_processor(data):
        time.sleep(1)  # Simulate heavy work
        return data * 2

    queue = JobQueue()
    queue.add_job(1, 10)
    queue.add_job(1, 10)  # Adding same ID to test race condition

    # Start multiple threads trying to process the same job
    threads = []
    for _ in range(5):
        t = threading.Thread(target=queue.process_job, args=(1, slow_processor))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    print(f"Result: {queue.get_result(1)}")