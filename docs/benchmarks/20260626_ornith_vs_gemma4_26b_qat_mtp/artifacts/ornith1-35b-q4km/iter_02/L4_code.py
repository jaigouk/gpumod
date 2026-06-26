import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # 1. Create a lock to protect shared state
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        # 2. Acquire lock before modifying shared state
        with self._lock:
            self.jobs[job_id] = data
            return job_id

    def process_job(self, job_id, processor):
        # 3. Acquire lock to make the check-process-write-delete sequence atomic
        with self._lock:
            if job_id not in self.jobs:
                return False

            data = self.jobs[job_id]

            # Release lock during processing if the processor is slow/external,
            # OR keep it held if you want to prevent other threads from 
            # touching the queue while this job is being worked on.
            # For strict consistency with the original logic (preventing 
            # re-processing), we keep the lock held, but typically you 
            # might pop the job, release lock, process, then re-acquire lock.
            # 
            # However, to strictly fix the race condition described (simultaneous writes),
            # simply holding the lock around the dictionary operations is sufficient.

            result = processor(data)

            # BUG FIX: These writes are now protected by the lock
            self.results[job_id] = result
            del self.jobs[job_id]

            return True

    def get_result(self, job_id):
        # 4. Acquire lock to safely read shared state
        with self._lock:
            return self.results.get(job_id)