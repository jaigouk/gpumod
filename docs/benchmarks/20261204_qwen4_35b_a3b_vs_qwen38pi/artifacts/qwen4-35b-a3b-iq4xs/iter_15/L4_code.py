import threading


class JobQueue:
    def __init__(self):
        self._jobs = {}
        self._results = {}
        # Single lock guarding ALL shared state. Never call user code
        # while holding it.
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically *claim* the job. pop() makes the check-and-remove one
        # indivisible step, so exactly one thread can win for a given id.
        with self._lock:
            if job_id not in self._jobs:
                return False
            data = self._jobs.pop(job_id)

        # Run the processor OUTSIDE the lock. Holding it here would serialize
        # every job and throw away all the concurrency you're trying to get.
        result = processor(data)

        with self._lock:
            self._results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)

    def pending_count(self):
        with self._lock:
            return len(self._jobs)