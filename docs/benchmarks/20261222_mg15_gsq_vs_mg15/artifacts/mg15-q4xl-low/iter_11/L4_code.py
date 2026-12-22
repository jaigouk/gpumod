import threading

class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # One lock protects both `jobs` and `results` to keep
        # check / claim / store operations atomic.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: check existence and remove it
        # from `jobs` while holding the lock. Only one thread
        # can succeed in claiming a given job_id.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Process outside the lock so other jobs can be
        # added / claimed / retrieved concurrently, and a
        # slow processor doesn't block the whole queue.
        # The job is already claimed, so no other thread
        # will process it.
        try:
            result = processor(data)
        except Exception:
            # Optional: re-queue on failure, or store the error.
            # Here we simply don't store a result.
            # To re-queue, uncomment the next block:
            # with self._lock:
            #     self.jobs[job_id] = data
            raise

        # Store the result atomically under the lock.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)