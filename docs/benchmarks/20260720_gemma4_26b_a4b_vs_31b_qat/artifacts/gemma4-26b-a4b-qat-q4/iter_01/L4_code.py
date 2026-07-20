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
        # 1. Atomic check and retrieval
        with self._lock:
            if job_id not in self.jobs:
                return False

            # We use .pop() to remove the job from the queue immediately.
            # This ensures that even if another thread is running the processor,
            # no other thread can "pick up" this same job_id.
            data = self.jobs.pop(job_id)

        # 2. Heavy processing happens OUTSIDE the lock.
        # This allows other threads to call add_job or get_result 
        # while this thread is working.
        result = processor(data)

        # 3. Atomic write of the result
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
    queue.add_job(2, 20)

    # Start multiple threads trying to process the same jobs
    threads = []
    for _ in range(5):
        t1 = threading.Thread(target=queue.process_job, args=(1, slow_processor))
        t2 = threading.Thread(target=queue.process_job, args=(2, slow_processor))
        threads.extend([t1, t2])
        t1.start()
        t2.start()

    for t in threads:
        t.join()

    print(f"Result 1: {queue.get_result(1)}") # Expected: 20
    print(f"Result 2: {queue.get_result(2)}") # Expected: 40