import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()  # Lock for synchronizing access

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:
            # Attempt to pop the job from the queue atomically
            data = self.jobs.pop(job_id, None)
            if data is None:
                return False  # Job not found

            # Process the job and store result under lock
            result = processor(data)
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)