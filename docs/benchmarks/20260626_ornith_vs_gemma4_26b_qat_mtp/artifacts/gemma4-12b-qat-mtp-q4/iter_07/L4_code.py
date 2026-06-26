import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        data = None

        # Phase 1: Atomically check existence and remove the job
        # We "pop" the job so that no other thread can pick it up
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Phase 2: Process the data outside of the lock
        # This allows other threads to add/process jobs while this one is working
        result = processor(data)

        # Phase 3: Atomically store the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

# Example Usage:
if __name__ == "__main__":
    import time

    def sample_processor(data):
        time.sleep(0.1)  # Simulate work
        return f"Processed: {data}"

    jq = JobQueue()
    jq.add_job("1", "Task Data")

    # Simulate two threads trying to process the same job simultaneously
    # Only one should succeed (return True), the other should return False
    t1 = threading.Thread(target=lambda: print(f"Thread 1: {jq.process_job('1', sample_processor)}"))
    t2 = threading.Thread(target=lambda: print(f"Thread 2: {jq.process_job('1', sample_processor)}"))

    t1.start()
    t2.start()
    t1.join()
    t2.join()

    print(f"Final Result: {jq.get_result('1')}")