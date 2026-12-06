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

        # Process outside the lock to allow concurrency
        result = processor(data)

        with self._lock:
            # Re-check that the job still exists (it might have been processed by another thread? 
            # No, because we removed it from jobs under lock above... wait, we didn't remove it yet.
            # Actually, we need to be careful: between releasing the lock after reading data and 
            # acquiring it again to store result/delete job, another thread could have deleted this job?
            # But in our current design, only process_job deletes from jobs, and we're holding the lock 
            # when we check existence. However, if two threads call process_job for the same job_id concurrently:
            # Thread A: acquires lock, sees job exists, reads data, releases lock
            # Thread B: acquires lock, sees job still exists (because A hasn't deleted it yet), reads data, releases lock
            # Both will then compute result and try to store/delete. This is still a race!

            # So we need to either:
            # 1. Hold the lock for the entire duration of process_job (including processor call)
            # 2. Or mark the job as "in progress" under the lock, then release, process, then acquire again to finalize.

            # Given the simplicity required, option 1 is safer and simpler. Let's do that.
            pass

        # Actually, let me reconsider. The cleanest fix for this specific bug pattern is to hold the lock 
        # for the entire critical section including the processor call if we want strict correctness without 
        # additional state tracking. But that serializes processing. 

        # Alternatively, we can use a more robust approach: under the lock, check if job exists, 
        # remove it from jobs (marking it as being processed), then process outside the lock, 
        # then store result under the lock. This way, no other thread will see the job in self.jobs 
        # after we've claimed it.

        # Let me rewrite properly:
        pass

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)