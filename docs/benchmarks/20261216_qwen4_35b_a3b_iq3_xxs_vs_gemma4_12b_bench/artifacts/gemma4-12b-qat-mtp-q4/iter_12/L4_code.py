import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A lock to protect access to the shared dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        data = None

        # 1. Critical Section: Check and "Claim" the job
        with self.lock:
            if job_id not in self.jobs:
                return False

            # Retrieve data and remove from 'jobs' immediately 
            # so no other thread can pick it up.
            data = self.jobs.pop(job_id)

        # 2. Processing: Happens outside the lock.
        # This allows other threads to process different jobs 
        # simultaneously without being blocked.
        result = processor(data)

        # 3. Critical Section: Record the result
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)

# Example usage:
def sample_processor(data):
    # Simulate work
    return f"Processed: {data}"

if __name__ == "__main__":
    queue = JobQueue()
    queue.add_job("1", "Task A")

    # This is now safe to call from multiple threads
    success = queue.process_job("1", sample_processor)
    print(f"Success: {success}, Result: {queue.get_result('1')}")