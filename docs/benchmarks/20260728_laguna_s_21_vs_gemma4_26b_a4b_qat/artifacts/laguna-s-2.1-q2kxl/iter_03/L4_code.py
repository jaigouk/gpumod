import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self.lock = threading.Lock()

    def add_job(self, job_id, data):
        with self.lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self.lock:
            if job_id not in self.jobs:
                return False

            # Move job to results atomically before processing
            # Actually, let's handle this more carefully - we need to 
            # reserve the job first, then process it, then move results

        # Better approach: reserve the job, process, then store result
        with self.lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs[job_id]  # Get reference to data

        # Process outside of lock to avoid blocking others during processing
        result = processor(data)

        # Now store the result and remove job atomically
        with self.lock:
            if job_id not in self.jobs:
                # Job was removed by another thread, don't process
                return False
            self.results[job_id] = result
            del self.jobs[job_id]
        return True

    def get_result(self, job_id):
        with self.lock:
            return self.results.get(job_id)