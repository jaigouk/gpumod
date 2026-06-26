import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # A lock to synchronize access to the jobs and results dictionaries
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        data = None

        # Step 1: Atomically "claim" the job.
        # We use .pop() to ensure that only one thread can successfully 
        # retrieve the data. If the key is missing, it returns None.
        with self.lock:
            if job_id not in self.jobs:
                return False
            # .pop() removes the job from the queue so no other 
            # thread can process it while this one is working.
            data = self.jobs.pop(job_id)

        # Step 2: Process the data outside of the lock.
        # This is crucial: we do NOT want to hold the lock while 
        # running the processor, otherwise we would block all other 
        # threads from adding or processing different jobs.
        result = processor(data)

        # Step 3: Atomically save the result.
        with self.lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)