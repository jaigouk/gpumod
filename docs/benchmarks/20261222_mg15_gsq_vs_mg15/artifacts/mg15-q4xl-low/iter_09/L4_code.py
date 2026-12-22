import threading


class JobQueue:
    def __init__(self):
        self.jobs = {}
        self.results = {}
        # Single lock protects both `jobs` and `results`.
        # Use it only for short, atomic dict operations — never
        # while running user code (`processor`).
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self.jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job: check existence and remove it
        # in one critical section. This prevents two threads from
        # processing (and writing a result for) the same job_id.
        with self._lock:
            if job_id not in self.jobs:
                return False
            data = self.jobs.pop(job_id)

        # Run the processor OUTSIDE the lock so other threads can
        # add / process / fetch results concurrently.
        try:
            result = processor(data)
        except Exception:
            # On failure, put the job back so it can be retried,
            # then propagate the error.
            with self._lock:
                self.jobs[job_id] = data
            raise

        # Store the result atomically under the lock.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)