import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Initialize a lock to synchronize access to shared resources
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        data = None

        # Step 1: Safely "pop" the job from the queue
        # We use a lock here to ensure only one thread can claim a specific job_id
        with self.lock:
            if job_id not in self.jobs:
                return False
            # .pop() removes the item and returns it in one atomic step
            data = self.jobs.pop(job_id)

        # Step 2: Process the data outside of the lock.
        # This is critical: if processor(data) takes a long time,
        # we don't want to block other threads from adding/processing jobs.
        result = processor(data)

        # Step 3: Safely write the result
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

    queue = JobQueue()

    def mock_processor(data):
        # Simulate a time-consuming task
        time.sleep(random.uniform(0.1, 0.5))
        return f"Processed: {data}"

    # Adding jobs
    for i in range(5):
        queue.add_job(f"id_{i}", f"payload_{i}")

    # Simulate concurrent processing
    threads = []
    for i in range(5):
        t = threading.Thread(target=queue.process_job, args=(f"id_{i}", mock_processor))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    # Check results
    for i in range(5):
        print(f"Result for id_{i}: {queue.get_result(f'id_{i}')}")