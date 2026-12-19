import threading


class JobQueue:
    _MISSING = object()

    def __init__(self):
        self._jobs = {}
        self._results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomic claim: pop() returns the data to exactly one caller;
        # everyone else gets the sentinel and exits.
        with self._lock:
            data = self._jobs.pop(job_id, self._MISSING)
            if data is self._MISSING:
                return False

        # Lock released here: the processor may be slow or re-enter the queue.
        result = processor(data)

        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)