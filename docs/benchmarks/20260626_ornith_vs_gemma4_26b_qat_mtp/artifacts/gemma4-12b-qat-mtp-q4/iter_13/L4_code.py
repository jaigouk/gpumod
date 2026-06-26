import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A lock to ensure thread-safe access to the dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        data = None

        # Critical Section: Check existence and remove the job atomically
        with self.lock:
            if job_id not in self.jobs:
                return False
            # pop() removes the key and returns the value in one go
            data = self.jobs.pop(job_id)

        # Processing happens OUTSIDE the lock. 
        # This allows multiple threads to run processors concurrently.
        result = processor(data)

        # Critical Section: Update the results dictionary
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

    def sample_processor(data):
        time.sleep(random.random()) # Simulate work
        return f"Processed: {data}"

    queue = JobQueue()
    queue.add_job("job1", "Task A")
    queue.add_job("job2", "Task B")

    # Simulate concurrent processing
    def worker(jid):
        success = queue.process_job(jid, sample_processor)
        if success:
            print(f"Finished {jid}: {queue.get_result(jid)}")
        else:
            print(f"Job {jid} was already processed or doesn't exist.")

    threads = [threading.Thread(target=worker, args=("job1",)) for _ in range(2)]
    threads.append(threading.Thread(target=worker, args=("job2",)))

    for t in threads: t.start()
    for t in threads: t.join()