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

        # Critical Section: Check and claim the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # By popping the job here, we ensure that no other thread 
            # can "claim" this job ID while it's being processed.
            data = self.jobs.pop(job_id)

        # Perform the actual work outside the lock.
        # This allows other threads to add or process different jobs 
        # concurrently while this one is running.
        result = processor(data)

        # Critical Section: Store the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

# Example Usage:
if __name__ == "__main__":
    import time

    queue = JobQueue()

    def sample_processor(data):
        time.sleep(0.1)  # Simulate work
        return f"Processed: {data}"

    queue.add_job("task1", "Some data")

    # Even if multiple threads try to process the same job_id,
    # only one will succeed in "popping" it from the dictionary.
    t1 = threading.Thread(target=queue.process_job, args=("task1", sample_processor))
    t2 = threading.Thread(target=queue.process_job, args=("task1", sample_processor))

    t1.start()
    t2.start()
    t1.join()
    t2.join()

    print(f"Result: {queue.get_result('task1')}")