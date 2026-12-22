import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Single lock protecting both `jobs` and `results`.
        # Dict operations are not guaranteed atomic for compound
        # check-then-act sequences, so all accesses must be locked.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: check existence and remove it
        # in one critical section. This prevents two threads from
        # processing the same job, and prevents KeyError / duplicate
        # deletion races.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock to allow parallel processing
        # and avoid blocking other threads during (potentially
        # slow) work. The job is already claimed, so no other
        # thread can process it.
        result = processor(data)

        # Store the result atomically.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)