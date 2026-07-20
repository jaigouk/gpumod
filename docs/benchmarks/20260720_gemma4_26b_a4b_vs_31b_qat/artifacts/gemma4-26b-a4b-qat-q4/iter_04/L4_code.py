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
        # 1. Atomic "Claim" Phase
        # We use the lock to check if the job exists and remove it immediately.
        # This ensures no two threads can ever "claim" the same job_id.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # 2. Computation Phase
        # We perform the actual work OUTSIDE the lock. 
        # This allows other threads to add/get jobs while this one processes.
        result = processor(data)

        # 3. Result Storage Phase
        # Re-acquire the lock only to write the result.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

# Example Usage/Test
if __name__ == "__main__":
    import time

    def slow_processor(data):
        time.sleep(1)  # Simulate heavy work
        return data * 2

    queue = JobQueue()
    queue.add_job("task1", 10)

    # Simulate multiple threads trying to process the same job
    def worker():
        success = queue.process_job("task1", slow_processor)
        print(f"Worker success: {success}")

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)

    t1.start()
    t2.start()
    t1.join()
    t2.join()

    print(f"Result: {queue.get_result('task1')}")