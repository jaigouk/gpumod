import threading

# Sentinel distinct from None, since job data may legitimately be None.
_MISSING = object()


class JobQueue:
    def __init__(self):
        self._jobs = {}
        self._results = {}
        self._lock = threading.Lock()

    def add_job(self, job_id, data):
        with self._lock:
            self._jobs[job_id] = data
        return job_id

    def process_job(self, job_id, processor):
        # Atomically claim the job. pop() returns the data to exactly one
        # caller; every other thread gets _MISSING and bails out.
        with self._lock:
            data = self._jobs.pop(job_id, _MISSING)

        if data is _MISSING:
            return False

        # Lock deliberately released here: `processor` is arbitrary user code
        # and must not run while holding the queue lock.
        try:
            result = processor(data)
        except BaseException:
            # Don't silently drop the job if the processor blows up.
            with self._lock:
                self._jobs[job_id] = data
            raise

        with self._lock:
            self._results[job_id] = result
        return True

    def get_result(self, job_id):
        with self._lock:
            return self._results.get(job_id)