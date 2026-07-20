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
        # 1. Atomically check if the job exists and "claim" it.
        # We use pop() inside the lock so that no other thread can 
        # pick up the same job_id.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # 2. Perform the actual processing OUTSIDE the lock.
        # This allows other threads to add/process other jobs 
        # while this one is running.
        try:
            result = processor(data)
            job_success = True
        except Exception as e:
            result = e
            job_success = False

        # 3. Atomically save the result.
        with self._lock:
            self.results[job_id] = result

        return job_success

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)

# --- Example Usage / Test ---
if __name__ == "__main__":
    import time

    queue = JobQueue()

    def heavy_task(data):
        time.sleep(1)  # Simulate long work
        return data * 2

    # Add a job
    queue.add_job("job1", 21)

    # Simulate multiple threads trying to process the SAME job simultaneously
    def worker():
        success = queue.process_job("job1", heavy_task)
        print(f"Worker processed job: {success}")

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)

    t1.start()
    t2.start()

    t1.join()
    t2.join()

    print(f"Final Result: {queue.get_result('job1')}")