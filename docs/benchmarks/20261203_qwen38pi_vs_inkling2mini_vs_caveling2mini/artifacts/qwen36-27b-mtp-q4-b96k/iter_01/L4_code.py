def process_job(self, job_id, processor):
    with self.lock:
        if job_id not in self.jobs:
            return False
        data = self.jobs[job_id]
        result = processor(data) # Blocked here!
        self.results[job_id] = result
        del self.jobs[job_id]
        return True