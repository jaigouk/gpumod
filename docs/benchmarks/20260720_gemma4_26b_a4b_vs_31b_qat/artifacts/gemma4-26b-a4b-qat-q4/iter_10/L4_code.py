import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A single lock to protect access to the shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # 1. Atomically check for existence and remove the job from the queue.
        # Using .pop() inside the lock ensures that only ONE thread can 
        # ever "claim" a specific job_id.
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # 2. Execute the processor OUTSIDE the lock.
        # This is crucial! If processor(data) takes 10 seconds, we don't 
        # want to block other threads from adding jobs or getting results.
        try:
            result = processor(data)
            processing_successful = True
        except Exception as e:
            result = e
            processing_successful = False

        # 3. Atomically store the result.
        with self.lock:
            self.results[job_id] = result

        return processing_successful

    def get_result(self, job_id):
        with self.lock:
            # Using .get() is safe, but we wrap it in a lock to ensure 
            # memory visibility across different threads.
            return self.results.get(job_id)

# --- Example Usage / Testing ---
if __name__ == "__main__":
    import time

    def slow_processor(data):
        time.sleep(1)  # Simulate heavy work
        return data * 2

    queue = JobQueue()
    queue.add_job(1, 10)
    queue.add_job(2, 20)

    # Create multiple threads trying to process the same job
    def worker(job_id):
        success = queue.process_job(job_id, slow_processor)
        print(f"Job {job_id} processed successfully: {success}")

    threads = []
    # Attempt to process job 1 four times simultaneously
    for _ in range(4):
        t = threading.Thread(target=worker, args=(1,))
        threads.append(t)
        t.start()

    # Process job 2 normally
    t2 = threading.Thread(target=worker, args=(2,))
    threads.append(t2)
    t2.start()

    for t in threads:
        t.join()

    print(f"Final Results: {queue.get_result(1)}, {queue.get_result(2)}")