import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A lock to protect access to the shared dictionaries
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. Attempt to "claim" the job by removing it from the queue atomically
        with self._lock:
            data = self.jobs.pop(job_id, None)

        # If data is None, the job was either never there or already claimed by another thread
        if data is None:
            return False

        # 2. Perform the actual processing outside of the lock.
        # This is crucial so we don't block other threads from adding/getting jobs.
        result = processor(data)

        # 3. Store the result
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

# --- Example Usage/Test ---
if __name__ == "__main__":
    import time

    def slow_processor(data):
        time.sleep(0.1)  # Simulate work
        return data * 2

    queue = JobQueue()
    queue.add_job("job1", 10)

    # Simulate two threads trying to process the same job
    def worker():
        success = queue.process_job("job1", slow_processor)
        print(f"Worker success: {success}")

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)

    t1.start()
    t2.start()
    t1.join()
    t2.join()

    print(f"Result: {queue.get_result('job1')}")