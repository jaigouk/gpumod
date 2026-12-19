import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Single lock protects both `jobs` and `results`.
        # It must be held whenever checking, inserting, or removing
        # entries, so two threads cannot both pass the `in` check
        # and process/delete the same job.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: check existence and remove it
        # from the queue under the lock. Only one thread can
        # successfully claim a given job_id.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock so other threads are not blocked
        # while `processor` runs. The job is already claimed, so
        # it cannot be processed twice.
        result = processor(data)

        # Store the result atomically.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)