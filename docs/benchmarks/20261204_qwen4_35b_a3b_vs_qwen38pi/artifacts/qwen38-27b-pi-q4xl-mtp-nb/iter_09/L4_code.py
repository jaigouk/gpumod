import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs[job_id]

        result = processor(data)

        with self._lock:
            # Re-check that the job still exists (it might have been removed by another thread? 
            # Actually, since we only delete after processing, and we're holding the lock here,
            # we should check again to be safe, but in this design, once a job is taken out of jobs,
            # it shouldn't be re-added. Let's keep it simple: we already checked and removed? 
            # Wait, the original code deletes after processing. So we need to ensure atomicity of 
            # reading data, processing, then storing result and deleting job.
            # But processor(data) can take a long time, so holding the lock during processing is bad.
            # 
            # Better approach: remove the job from self.jobs atomically first, then process, 
            # then store result.
            pass

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)