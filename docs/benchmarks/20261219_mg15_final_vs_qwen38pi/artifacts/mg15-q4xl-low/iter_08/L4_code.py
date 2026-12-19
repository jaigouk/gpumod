import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Single lock protecting both dicts.
        # Use RLock if re-entrancy is needed, Lock is sufficient here.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: check existence and remove it
        # while holding the lock. Only one thread can succeed,
        # preventing duplicate processing and lost updates.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock so other threads can run
        # concurrently and don't block on slow processor work.
        result = processor(data)

        # Store result atomically.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)