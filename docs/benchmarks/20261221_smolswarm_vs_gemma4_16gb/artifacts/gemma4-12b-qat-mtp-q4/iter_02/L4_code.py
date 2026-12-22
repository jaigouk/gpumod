import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A lock to synchronize access to the shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. Atomically "claim" the job from the queue.
        # By using pop() inside the lock, we ensure that only one thread 
        # can successfully retrieve the data for a specific job_id.
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # 2. Process the job outside of the lock.
        # This is crucial: we do not hold the lock while running the 
        # processor, allowing other threads to process other jobs 
        # in parallel.
        try:
            result = processor(data)
        except Exception as e:
            # Optional: Handle errors (e.g., log them or re-add to queue)
            print(f"Error processing job {job_id}: {e}")
            return False

        # 3. Store the result inside the lock.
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
        # Simulate work
        time.sleep(random.random())
        return f"Processed: {data}"

    queue = JobQueue()
    queue.add_job("task1", "Input Data A")
    queue.add_job("task2", "Input Data B")

    # Simulate multiple threads trying to process the same job
    def worker(job_id):
        success = queue.process_job(job_id, mock_processor)
        print(f"Thread finished job {job_id}: {success}")

    threads = [
        threading.Thread(target=worker, args=("task1",)),
        threading.Thread(target=worker, args=("task1",)), # Duplicate call
        threading.Thread(target=worker, args=("task2",))
    ]

    for t in threads: t.start()
    for t in threads: t.join()

    print(f"Final results: {queue.results}")