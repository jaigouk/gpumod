import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Create a lock object to synchronize access to the dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        data = None

        # Step 1: Atomically check and "claim" the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # .pop() removes the item and returns it in one atomic step
            # This prevents other threads from picking up the same job
            data = self.jobs.pop(job_id)

        # Step 2: Perform the processing OUTSIDE the lock.
        # This allows multiple threads to run the 'processor' function
        # concurrently, which is the goal of a multi-threaded queue.
        try:
            result = processor(data)
        except Exception as e:
            print(f"Error processing job {job_id}: {e}")
            return False

        # Step 3: Atomically store the result
        with self.lock:
            self.results[job_id] = result
            return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

# Example Usage:
if __name__ == "__main__":
    def sample_processor(data):
        return f"Processed: {data}"

    queue = JobQueue()
    queue.add_job("task1", "some_data")

    # Simulate concurrent access
    t1 = threading.Thread(target=queue.process_job, args=("task1", sample_processor))
    t2 = threading.Thread(target=queue.process_job, args=("task1", sample_processor))

    t1.start()
    t2.start()
    t1.join()
    t2.join()

    print(f"Result: {queue.get_result('task1')}")