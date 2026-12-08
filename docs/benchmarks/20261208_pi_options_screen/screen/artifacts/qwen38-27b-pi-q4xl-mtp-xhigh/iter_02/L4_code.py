import threading

_MISSING = object()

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
        # Atomically claim the job. This makes "check existence + remove"
        # one critical section, so two threads cannot both process the same id.
        with self._lock:
            data = self.jobs.pop(job_id, _MISSING)
            if data is _MISSING:
                return False

        # Do not hold the lock while running arbitrary processor code.
        result = processor(data)

        # Publish the result under the same lock that protects shared state.
        with self._lock:
            self.results[job_id] = result

        return True

    def get_result(self, job_id):
        with self._lock:
            return self.results.get(job_id)